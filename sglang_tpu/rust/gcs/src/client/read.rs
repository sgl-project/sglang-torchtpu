use super::dest::{Dst, PageLayout};
use super::*;

// Arbitrary; healthy 256-page reads (512 MB) finish in 0.1-0.3 s end to end.
const DIRECTPATH_STREAM_OPEN_TIMEOUT: Duration = Duration::from_millis(1000);

impl GcsClient {
    /// `stats` is Some for the reads of a batch when tail hedging is on.
    pub(super) async fn read_bounded(
        &self,
        key: &str,
        dst: &Dst,
        size: usize,
        stats: Option<&sched::BatchStats>,
    ) -> Result<usize, String> {
        let started = std::time::Instant::now();
        // This future owns every raw-pointer access. Timeout drops it on this task;
        // transport tasks own only Bytes. Batch/stripe callers still join all tasks.
        let result = tokio::time::timeout(self.inner.operation_timeout, async {
            match stats {
                Some(stats) => self.read_hedged(key, dst, size, stats).await,
                None => self.read_impl(key, dst, size, None).await,
            }
        })
        .await
        .map_err(|_| "GCS read operation deadline exceeded".to_string())
        .and_then(|result| result);
        if let Some(stats) = stats {
            match &result {
                Ok(_) => stats.record_finished(started.elapsed()),
                Err(_) => stats.record_failed(),
            }
        }
        result
    }

    /// Whole-object read that is duplicated once it outlives the batch's hedge timer. The
    /// duplicate starts on the least-active channel (usually not the primary's, but nothing
    /// excludes it) and reads into a private buffer; the first read to succeed wins. A
    /// duplicate holds its own slot of the client's read budget, so hedging never exceeds the
    /// limit; while the budget is full the read keeps waiting and the timer is re-checked.
    ///
    /// Single writer: `dst` is written by the primary read, or by the copy of the
    /// duplicate's buffer after the primary was dropped, never by both at once. If the primary
    /// failed after a partial write, the winning duplicate overwrites all `size` bytes.
    async fn read_hedged(
        &self,
        key: &str,
        dst: &Dst,
        size: usize,
        stats: &sched::BatchStats,
    ) -> Result<usize, String> {
        use futures_util::future::{select, Either};
        let telemetry = &self.inner.telemetry;
        let mut primary = Box::pin(self.read_impl(key, dst, size, None));
        let hedge_due = Box::pin(stats.hedge_due(&self.inner.read_budget));
        let duplicate_permit = match select(primary.as_mut(), hedge_due).await {
            Either::Left((result, _)) => return result,
            Either::Right((permit, _)) => permit,
        };
        telemetry.hedges_fired.fetch_add(1, Ordering::Relaxed);
        let mut duplicate_buf = vec![0u8; size];
        let duplicate_dst = Dst::Ptr(duplicate_buf.as_mut_ptr() as usize);
        let mut duplicate = Box::pin(self.read_impl(key, &duplicate_dst, size, None));
        match select(primary.as_mut(), duplicate.as_mut()).await {
            Either::Left((Ok(read), _)) => return Ok(read),
            // The first finisher failed: the other one decides.
            Either::Left((Err(primary_error), _)) => {
                if duplicate.await.is_err() {
                    return Err(primary_error);
                }
            }
            Either::Right((Ok(_), _)) => {}
            Either::Right((Err(_), _)) => {
                drop(duplicate_permit);
                return primary.await;
            }
        }
        // Stop the primary before touching its destination.
        drop(primary);
        telemetry.hedges_won.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `read_impl` validated `dst` for `size` bytes and the primary is dropped.
        unsafe { dst.write(0, &duplicate_buf) };
        Ok(size)
    }

    pub(super) async fn read_impl(
        &self,
        key: &str,
        dst: &Dst,
        size: usize,
        mut generation: Option<i64>,
    ) -> Result<usize, String> {
        dst.validate(size)?;
        let clean_key = Self::normalize_key(key);
        if size == 0 {
            return Ok(0);
        }
        let now_ms = now_epoch_ms();

        let token = self.inner.token_provider.get_token().await?;
        let mut routing_tok = self.inner.routing_token.read().unwrap().clone();
        let mut read_handle: Vec<u8> = Vec::new();
        let mut validated_size: Option<u64> = None;
        let mut prefer_tls = false;

        for attempt in 0..4 {
            // Handle-opened streams omit metadata. A handle received before any
            // metadata cannot be paired safely with a later GetObject generation.
            if validated_size.is_none() {
                read_handle.clear();
            }
            let (chan, is_dp, _channel_guard) = self.pick_channel(prefer_tls);
            let mut grpc = tonic::client::Grpc::new(chan);
            if let Err(e) = grpc.ready().await {
                if is_dp {
                    prefer_tls = true;
                }
                if attempt == 3 {
                    return Err(format!("Channel not ready: {e}"));
                }
                continue;
            }

            let range_spec = [ReadRangeSpec {
                offset: 0,
                length: size as u64,
                read_id: 1,
            }];
            let req_bytes = encode_bidi_read_request(
                Some((
                    &self.inner.bucket,
                    clean_key,
                    generation,
                    &read_handle,
                    routing_tok.as_deref(),
                )),
                &range_spec,
            );

            // Keep `tx` open while reading responses so the server does not cancel the Bidi stream.
            let (tx, rx) = mpsc::channel::<Bytes>(4);
            let _ = tx.send(req_bytes).await;
            let mut req = tonic::Request::new(ReceiverStream::new(rx));
            self.attach_headers(&mut req, &token, false, routing_tok.as_deref());

            let path = PathAndQuery::from_static(BIDI_READ_OBJECT_PATH);
            let open = grpc.streaming(req, path, RawBytesCodec);
            let resp_res = if is_dp {
                // A lazy DirectPath reconnect can wait up to 10 s on the ALTS handshaker;
                // nothing is written yet, so retry this read over TLS instead.
                match tokio::time::timeout(DIRECTPATH_STREAM_OPEN_TIMEOUT, open).await {
                    Ok(res) => res,
                    Err(_) => {
                        eprintln!(
                            "GCS read of {clean_key}: DirectPath stream open exceeded {:?}, retrying over TLS",
                            DIRECTPATH_STREAM_OPEN_TIMEOUT
                        );
                        prefer_tls = true;
                        continue;
                    }
                }
            } else {
                open.await
            };
            let mut stream = match resp_res {
                Ok(resp) => resp.into_inner(),
                Err(status) => {
                    if let Some(redir) = self.extract_redirect_from_status(&status) {
                        if redir.routing_token.is_some() {
                            routing_tok = redir.routing_token;
                        }
                        if let Some(rh) = redir.read_handle {
                            read_handle = rh;
                        }
                        continue;
                    }
                    if is_dp && attempt == 2 {
                        prefer_tls = true;
                        continue;
                    }
                    if is_dp && attempt < 2 {
                        continue;
                    }
                    if status.code() == tonic::Code::NotFound {
                        self.inner.cache_metadata(
                            clean_key.to_string(),
                            CachedObjEntry {
                                exists: false,
                                size: 0,
                                cached_at_ms: now_ms,
                            },
                        );
                    }
                    return Err(format!(
                        "BidiReadObject failed ({}): {}",
                        status.code(),
                        status.message()
                    ));
                }
            };

            let mut total_copied = 0usize;
            let mut range_done = false;
            let mut stream_err: Option<tonic::Status> = None;

            while let Some(msg_res) = stream.next().await {
                match msg_res {
                    Ok(msg_bytes) => {
                        // Every chunk that carries a CRC32C is checked against it.
                        let decoded = decode_bidi_read_response_zero_copy(&msg_bytes)?;
                        if let Some(rh) = decoded.read_handle {
                            read_handle = rh;
                        }
                        if let Some(meta) = decoded.metadata {
                            if meta.size != size as u64 {
                                return Err(format!(
                                    "Object size mismatch: expected {size}, got {}",
                                    meta.size
                                ));
                            }
                            if meta.generation <= 0
                                || generation.is_some_and(|g| g != meta.generation)
                                || validated_size.is_some_and(|n| n != meta.size)
                                || (!meta.name.is_empty() && meta.name != clean_key)
                            {
                                return Err(
                                    "Incompatible object metadata during read retry".to_string()
                                );
                            }
                            validated_size = Some(meta.size);
                            generation = Some(meta.generation);
                            self.inner.cache_metadata(
                                clean_key.to_string(),
                                CachedObjEntry {
                                    exists: true,
                                    size: meta.size,
                                    cached_at_ms: now_ms,
                                },
                            );
                        }
                        for r in decoded.ranges {
                            let chunk_len = r.content_end.saturating_sub(r.content_start);
                            if chunk_len > 0 {
                                if r.read_id != 1
                                    || r.read_offset != total_copied as u64
                                    || chunk_len > size - total_copied
                                {
                                    return Err(format!(
                                        "Unexpected read range: id={}, offset={}, length={chunk_len}",
                                        r.read_id, r.read_offset
                                    ));
                                }
                                // SAFETY: `dst.validate(size)` passed and the range check above
                                // keeps `total_copied + chunk_len <= size`.
                                unsafe {
                                    dst.write(
                                        total_copied,
                                        &msg_bytes[r.content_start..r.content_end],
                                    );
                                }
                                total_copied += chunk_len;
                            }
                            if r.range_end {
                                range_done = true;
                            }
                        }
                        if range_done {
                            break;
                        }
                    }
                    Err(status) => {
                        stream_err = Some(status);
                        break;
                    }
                }
            }
            drop(tx);

            if let Some(status) = stream_err {
                if let Some(redir) = self.extract_redirect_from_status(&status) {
                    if redir.routing_token.is_some() {
                        routing_tok = redir.routing_token;
                    }
                    if let Some(rh) = redir.read_handle {
                        read_handle = rh;
                    }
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
                    "BidiReadObject stream error ({}): {}",
                    status.code(),
                    status.message()
                ));
            }

            if validated_size.is_none() {
                return Err("Whole-object read is missing object metadata".to_string());
            }
            if total_copied != size {
                return Err(format!("Short read: expected {size}, got {total_copied}"));
            }
            return Ok(total_copied);
        }

        Err(format!("BidiReadObject exhausted retries for {clean_key}"))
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
        let n = keys.len();
        if dst_ptrs.len() != n || sizes.len() != n {
            return vec![false; n];
        }
        let mut ranges = Vec::new();
        for (&address, &size) in dst_ptrs.iter().zip(&sizes) {
            if validate_ptr_range(address, size).is_err() {
                return vec![false; n];
            }
            if size != 0 {
                ranges.push((address, address + size));
            }
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return vec![false; n];
        }
        let reads = dst_ptrs.into_iter().zip(sizes);
        self.read_batch(
            keys,
            reads.map(|(ptr, size)| (Dst::Ptr(ptr), size)).collect(),
        )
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
    /// A false flag means the page must not be used: it may be partly written (a retry or a
    /// hedge rewrites the whole page, but a final failure leaves what arrived). A true flag
    /// means the whole object arrived, every chunk that carried a CRC32C matched it, and the
    /// object size equals the page size.
    pub unsafe fn batch_read_into_pages(
        &self,
        keys: Vec<String>,
        page_ids: Vec<usize>,
        bases: Vec<usize>,
        sizes: Vec<usize>,
        num_blocks: usize,
    ) -> Vec<bool> {
        let n = keys.len();
        let Ok(layout) = PageLayout::new(bases, sizes, num_blocks).map(Arc::new) else {
            return vec![false; n];
        };
        let mut seen = std::collections::HashSet::with_capacity(n);
        if page_ids.len() != n || !page_ids.iter().all(|&p| p < num_blocks && seen.insert(p)) {
            return vec![false; n];
        }
        let size = layout.object_size();
        let reads = page_ids
            .into_iter()
            .map(|page| (Dst::Page(layout.clone(), page), size));
        self.read_batch(keys, reads.collect())
    }

    /// Reads whole objects concurrently under the client's shared in-flight budget.
    /// Destinations must already be validated and non-overlapping.
    fn read_batch(&self, keys: Vec<String>, reads: Vec<(Dst, usize)>) -> Vec<bool> {
        let n = keys.len();
        if n == 0 {
            return Vec::new();
        }
        let stats = self
            .inner
            .tail_hedge
            .then(|| sched::BatchStats::new(n).map(Arc::new))
            .flatten();
        self.runtime.block_on(async {
            let deadline = tokio::time::Instant::now() + self.inner.page_batch_timeout;
            let mut join_set = tokio::task::JoinSet::new();
            for (idx, (key, (dst, size))) in keys.into_iter().zip(reads).enumerate() {
                let client = self.clone();
                let stats = stats.clone();
                join_set.spawn(async move {
                    let read = async {
                        // The budget is shared with every other read call of the client.
                        let _permit = client
                            .inner
                            .read_budget
                            .clone()
                            .acquire_owned()
                            .await
                            .unwrap();
                        client
                            .read_bounded(&key, &dst, size, stats.as_deref())
                            .await
                            == Ok(size)
                    };
                    // One deadline for the whole batch, the wait for a budget slot
                    // included: reads queued behind stalled ones end with the batch
                    // instead of each starting a timeout of its own. Dropping `read`
                    // stops every write to `dst`, as in `read_bounded`.
                    let ok = tokio::time::timeout_at(deadline, read)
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
