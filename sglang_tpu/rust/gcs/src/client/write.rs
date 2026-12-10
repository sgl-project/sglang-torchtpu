use super::*;

impl GcsClient {
    /// Creates an empty object only if none exists: Ok(true) when this call created it,
    /// Ok(false) when it already existed, Err for any other failure. One attempt, no retry. Rapid buckets
    /// accept only appendable objects.
    pub async fn create_if_absent_async(&self, key: &str) -> Result<bool, String> {
        let clean_key = Self::normalize_key(key);
        let token = self.inner.token_provider.get_token().await?;
        let (chan, _, _guard) = self.pick_channel(false);
        let mut grpc = tonic::client::Grpc::new(chan);
        grpc.ready()
            .await
            .map_err(|e| format!("Write channel not ready: {e}"))?;
        let (msg, _) = encode_bidi_write_request(
            Some(FirstWriteSpec {
                bucket: &self.inner.bucket,
                object: clean_key,
                metadata: &BTreeMap::new(),
                appendable: true,
                create_only: true,
            }),
            0,
            &[],
            true,
            true,
            true,
            Some(0),
        );
        let (tx, rx) = mpsc::channel::<Bytes>(1);
        let _ = tx.send(msg).await;
        drop(tx);
        let mut req = tonic::Request::new(ReceiverStream::new(rx));
        self.attach_headers(&mut req, &token, true, None);
        let path = PathAndQuery::from_static(BIDI_WRITE_OBJECT_PATH);
        let result = async {
            let mut stream = grpc.streaming(req, path, RawBytesCodec).await?.into_inner();
            while stream.message().await?.is_some() {}
            Ok::<(), tonic::Status>(())
        };
        let outcome = tokio::time::timeout(self.inner.operation_timeout, result)
            .await
            .map_err(|_| "GCS create operation deadline exceeded".to_string())?;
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
    pub(super) async fn write_from_ptr_bounded(
        &self,
        key: &str,
        src_ptr: usize,
        size: usize,
    ) -> Result<(), String> {
        tokio::time::timeout(
            self.inner.operation_timeout,
            self.write_from_ptr_impl(key, src_ptr, size),
        )
        .await
        .map_err(|_| "GCS write operation deadline exceeded".to_string())?
    }

    async fn write_from_ptr_impl(
        &self,
        key: &str,
        src_ptr: usize,
        size: usize,
    ) -> Result<(), String> {
        validate_ptr_range(src_ptr, size)?;
        let clean_key = Self::normalize_key(key);
        let now_ms = now_epoch_ms();
        let metadata = BTreeMap::new();

        let full_slice: &[u8] = if size == 0 {
            &[]
        } else {
            // SAFETY: `validate_ptr_range` rejected null and wrapping ranges above; the caller
            // of the batch API keeps `size` readable bytes at `src_ptr` alive and unmodified
            // until the call returns, and every write future is joined before it does.
            unsafe { std::slice::from_raw_parts(src_ptr as *const u8, size) }
        };
        let full_crc = crc32c::crc32c(full_slice);

        let token = self.inner.token_provider.get_token().await?;
        let mut routing_tok = self.inner.routing_token.read().unwrap().clone();
        let mut prefer_tls = false;

        for attempt in 0..4 {
            let (chan, is_dp, _channel_guard) = self.pick_channel(prefer_tls);
            let mut grpc = tonic::client::Grpc::new(chan);
            if let Err(e) = grpc.ready().await {
                if is_dp {
                    prefer_tls = true;
                }
                if attempt == 3 {
                    return Err(format!("Write channel not ready: {e}"));
                }
                continue;
            }

            let appendable = self.inner.use_appendable.load(Ordering::Relaxed);
            let mut messages = Vec::with_capacity((size / MAX_WRITE_CHUNK_BYTES) + 2);

            if size == 0 {
                let (msg, _) = encode_bidi_write_request(
                    Some(FirstWriteSpec {
                        bucket: &self.inner.bucket,
                        object: clean_key,
                        metadata: &metadata,
                        appendable,
                        create_only: false,
                    }),
                    0,
                    &[],
                    true,
                    true,
                    true,
                    Some(full_crc),
                );
                messages.push(msg);
            } else {
                let mut offset = 0usize;
                while offset < size {
                    let end = (offset + MAX_WRITE_CHUNK_BYTES).min(size);
                    let is_first = offset == 0;
                    let is_last = end == size;
                    let first_spec = if is_first {
                        Some(FirstWriteSpec {
                            bucket: &self.inner.bucket,
                            object: clean_key,
                            metadata: &metadata,
                            appendable,
                            create_only: false,
                        })
                    } else {
                        None
                    };
                    let (msg, _) = encode_bidi_write_request(
                        first_spec,
                        offset as i64,
                        &full_slice[offset..end],
                        is_last,
                        is_last,
                        is_last,
                        if is_last { Some(full_crc) } else { None },
                    );
                    messages.push(msg);
                    offset = end;
                }
            }

            let (tx, rx) = mpsc::channel::<Bytes>(messages.len() + 2);
            for m in messages {
                let _ = tx.send(m).await;
            }
            // For BidiWriteObject with finish_write=true, half-closing the request stream after sending
            // all chunks signals completion cleanly.
            drop(tx);

            let mut req = tonic::Request::new(ReceiverStream::new(rx));
            self.attach_headers(&mut req, &token, appendable, routing_tok.as_deref());

            let path = PathAndQuery::from_static(BIDI_WRITE_OBJECT_PATH);
            let mut finalized_ok = false;
            let result = match grpc.streaming(req, path, RawBytesCodec).await {
                Err(status) => Err(status),
                Ok(response) => {
                    let mut stream = response.into_inner();
                    loop {
                        match stream.message().await {
                            Ok(Some(bytes)) => {
                                let decoded = decode_bidi_write_response(&bytes)?;
                                finalized_ok |= decoded.resource.is_some()
                                    || decoded.persisted_size == Some(size as u64);
                            }
                            Ok(None) => break Ok(()),
                            Err(status) => break Err(status),
                        }
                    }
                }
            };

            if let Err(status) = result {
                if let Some(redir) = self.extract_redirect_from_status(&status) {
                    if redir.routing_token.is_some() {
                        routing_tok = redir.routing_token;
                    }
                    continue;
                }
                if status.code() == tonic::Code::InvalidArgument && appendable {
                    self.inner.use_appendable.store(false, Ordering::Relaxed);
                    continue;
                }
                if is_dp && attempt == 2 {
                    prefer_tls = true;
                    continue;
                }
                if is_dp && attempt < 2 {
                    continue;
                }
                return Err(format!(
                    "BidiWriteObject stream error ({}): {}",
                    status.code(),
                    status.message()
                ));
            }

            if finalized_ok {
                self.inner.cache_metadata(
                    clean_key.to_string(),
                    CachedObjEntry {
                        exists: true,
                        size: size as u64,
                        cached_at_ms: now_ms,
                    },
                );
                return Ok(());
            }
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
        self.runtime.block_on(async {
            let deadline = tokio::time::Instant::now() + self.inner.page_batch_timeout;
            let sem = Arc::new(Semaphore::new(128));
            let mut join_set = tokio::task::JoinSet::new();
            for idx in 0..n {
                let key = keys[idx].clone();
                let ptr = src_ptrs[idx];
                let sz = sizes[idx];
                let client = self.clone();
                let sem_clone = sem.clone();
                join_set.spawn(async move {
                    let write = async {
                        let _permit = sem_clone.acquire().await.unwrap();
                        client
                            .write_from_ptr_bounded(&key, ptr, sz)
                            .await
                            .inspect_err(|error| eprintln!("GCS write of {key} failed: {error}"))
                            .is_ok()
                    };
                    // One deadline for the whole batch, as in `read_batch`.
                    let ok = tokio::time::timeout_at(deadline, write)
                        .await
                        .unwrap_or(false);
                    (idx, ok)
                });
            }
            let mut results = vec![false; n];
            while let Some(res) = join_set.join_next().await {
                if let Ok((idx, ok)) = res {
                    results[idx] = ok;
                }
            }
            results
        })
    }
}
