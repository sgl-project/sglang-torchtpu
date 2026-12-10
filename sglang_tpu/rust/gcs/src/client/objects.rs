use super::*;
use backon::{ExponentialBuilder, Retryable};

// Arbitrary short backoff; probes run in parallel waves of up to 1024 keys.
const PROBE_RETRY_MIN_DELAY: Duration = Duration::from_millis(20);
const PROBE_RETRY_MAX_DELAY: Duration = Duration::from_millis(100);
const PROBE_RETRY_MAX_RETRIES: usize = 2;

impl GcsClient {
    pub async fn get_object_meta_async(&self, key: &str) -> Result<Option<ObjectMeta>, String> {
        tokio::time::timeout(self.inner.operation_timeout, self.get_object_meta_impl(key))
            .await
            .map_err(|_| "GCS metadata operation deadline exceeded".to_string())?
    }

    /// Retries failed lookups with jittered exponential backoff; only NotFound counts as a miss without a retry.
    pub(super) async fn get_object_meta_retrying(
        &self,
        key: &str,
    ) -> Result<Option<ObjectMeta>, String> {
        let backoff = ExponentialBuilder::default()
            .with_min_delay(PROBE_RETRY_MIN_DELAY)
            .with_max_delay(PROBE_RETRY_MAX_DELAY)
            .with_max_times(PROBE_RETRY_MAX_RETRIES)
            .with_jitter();
        let result = (|| self.get_object_meta_async(key)).retry(backoff).await;
        if let Err(error) = &result {
            eprintln!("GCS existence probe of {key} failed, reporting a miss: {error}");
        }
        result
    }

    pub(super) async fn get_object_meta_impl(
        &self,
        key: &str,
    ) -> Result<Option<ObjectMeta>, String> {
        let clean_key = Self::normalize_key(key);
        let now_ms = now_epoch_ms();
        let token = self.inner.token_provider.get_token().await?;
        let chan = self.pick_ctrl_channel();
        let mut grpc = tonic::client::Grpc::new(chan);
        grpc.ready()
            .await
            .map_err(|e| format!("Control channel not ready: {e}"))?;

        let req_bytes = encode_get_object_request(&self.inner.bucket, clean_key);
        let mut req = tonic::Request::new(req_bytes);
        self.attach_headers(&mut req, &token, false, None);

        let path = PathAndQuery::from_static(GET_OBJECT_PATH);
        match grpc.unary(req, path, RawBytesCodec).await {
            Ok(resp) => {
                let meta = decode_object_meta(&resp.into_inner())?;
                self.inner.cache_metadata(
                    clean_key.to_string(),
                    CachedObjEntry {
                        exists: true,
                        size: meta.size,
                        cached_at_ms: now_ms,
                    },
                );
                Ok(Some(meta))
            }
            Err(status) if status.code() == tonic::Code::NotFound => {
                self.inner.cache_metadata(
                    clean_key.to_string(),
                    CachedObjEntry {
                        exists: false,
                        size: 0,
                        cached_at_ms: now_ms,
                    },
                );
                Ok(None)
            }
            Err(status) => Err(format!(
                "GetObject failed for {clean_key} ({}): {}",
                status.code(),
                status.message()
            )),
        }
    }

    pub async fn exists_async(&self, key: &str) -> bool {
        let clean_key = Self::normalize_key(key);
        let now_ms = now_epoch_ms();
        if let Some(entry) = self.inner.meta_cache.get(clean_key) {
            if now_ms.saturating_sub(entry.cached_at_ms) <= self.inner.meta_cache_ttl_ms {
                return entry.exists;
            }
        }

        matches!(self.get_object_meta_retrying(clean_key).await, Ok(Some(_)))
    }

    pub async fn delete_object_async(&self, key: &str) -> Result<bool, String> {
        self.inner.delete_generation_async(key, None).await
    }

    /// Lists the objects under `prefix`.
    pub async fn list_objects_async(&self, prefix: &str) -> Result<Vec<ObjectMeta>, String> {
        let raw = self.inner.list_all_objects_raw_async(prefix).await?;
        let now_ms = now_epoch_ms();
        let mut valid = Vec::with_capacity(raw.len());
        for obj in raw {
            self.inner.cache_metadata(
                obj.name.clone(),
                CachedObjEntry {
                    exists: true,
                    size: obj.size,
                    cached_at_ms: now_ms,
                },
            );
            valid.push(obj);
        }
        Ok(valid)
    }

    /// Immediate subdirectories of `prefix` (names end with `/`).
    pub async fn list_dirs_async(&self, prefix: &str) -> Result<Vec<String>, String> {
        self.inner.list_dirs_async(prefix).await
    }

    pub async fn batch_delete_async(&self, keys: Vec<String>) -> usize {
        let sem = Arc::new(Semaphore::new(64));
        let mut join_set = tokio::task::JoinSet::new();
        for key in keys {
            let client = self.clone();
            let sem_clone = sem.clone();
            join_set.spawn(async move {
                let _permit = sem_clone.acquire().await.ok()?;
                client.delete_object_async(&key).await.ok()
            });
        }
        let mut deleted = 0usize;
        while let Some(res) = join_set.join_next().await {
            if let Ok(Some(true)) = res {
                deleted += 1;
            }
        }
        deleted
    }

    pub fn batch_exists(&self, keys: Vec<String>) -> Vec<bool> {
        if keys.is_empty() {
            return Vec::new();
        }
        self.runtime.block_on(async {
            let deadline = tokio::time::Instant::now() + self.inner.probe_batch_timeout;
            let sem = Arc::new(Semaphore::new(1024));
            let mut join_set = tokio::task::JoinSet::new();
            for (idx, key) in keys.into_iter().enumerate() {
                let client = self.clone();
                let sem_clone = sem.clone();
                join_set.spawn(async move {
                    let probe = async {
                        let _permit = sem_clone.acquire().await.unwrap();
                        client.exists_async(&key).await
                    };
                    // One deadline for the whole batch; a probe that runs out is a miss.
                    let ok = tokio::time::timeout_at(deadline, probe)
                        .await
                        .unwrap_or(false);
                    (idx, ok)
                });
            }
            let mut results = vec![false; join_set.len()];
            while let Some(res) = join_set.join_next().await {
                if let Ok((idx, ok)) = res {
                    results[idx] = ok;
                }
            }
            results
        })
    }
}

impl GcsClientInner {
    pub async fn list_all_objects_raw_async(
        &self,
        prefix: &str,
    ) -> Result<Vec<ObjectMeta>, String> {
        Ok(self.list_page_all_async(prefix, false).await?.objects)
    }

    pub async fn list_dirs_async(&self, prefix: &str) -> Result<Vec<String>, String> {
        Ok(self.list_page_all_async(prefix, true).await?.prefixes)
    }

    async fn list_page_all_async(
        &self,
        prefix: &str,
        delimiter: bool,
    ) -> Result<ListObjectsPage, String> {
        tokio::time::timeout(
            self.operation_timeout,
            self.list_all_objects_raw_impl(prefix, delimiter),
        )
        .await
        .map_err(|_| "GCS list operation deadline exceeded".to_string())?
    }

    pub(super) async fn delete_generation_async(
        &self,
        key: &str,
        generation: Option<i64>,
    ) -> Result<bool, String> {
        tokio::time::timeout(
            self.operation_timeout,
            self.delete_generation_impl(key, generation),
        )
        .await
        .map_err(|_| "GCS delete operation deadline exceeded".to_string())?
    }

    async fn delete_generation_impl(
        &self,
        key: &str,
        generation: Option<i64>,
    ) -> Result<bool, String> {
        let clean_key = GcsClient::normalize_key(key);
        self.meta_cache.remove(clean_key);
        let token = self.token_provider.get_token().await?;
        let chan = self.pick_ctrl_channel();
        let mut grpc = tonic::client::Grpc::new(chan);
        grpc.ready()
            .await
            .map_err(|e| format!("Control channel not ready: {e}"))?;

        let req_bytes = encode_delete_object_request(&self.bucket, clean_key, generation);
        let mut req = tonic::Request::new(req_bytes);
        self.attach_headers(&mut req, &token, false, None);

        let path = PathAndQuery::from_static(DELETE_OBJECT_PATH);
        match grpc.unary(req, path, RawBytesCodec).await {
            Ok(_) => Ok(true),
            Err(status) if status.code() == tonic::Code::NotFound => Ok(false),
            Err(status) => Err(format!(
                "DeleteObject failed for {clean_key} ({}): {}",
                status.code(),
                status.message()
            )),
        }
    }

    async fn list_all_objects_raw_impl(
        &self,
        prefix: &str,
        delimiter: bool,
    ) -> Result<ListObjectsPage, String> {
        let clean_prefix = GcsClient::normalize_key(prefix);
        let token = self.token_provider.get_token().await?;
        let mut all = ListObjectsPage::default();
        let mut page_token: Option<String> = None;

        loop {
            let chan = self.pick_ctrl_channel();
            let mut grpc = tonic::client::Grpc::new(chan);
            grpc.ready()
                .await
                .map_err(|e| format!("Control channel not ready: {e}"))?;

            let req_bytes = encode_list_objects_request(
                &self.bucket,
                clean_prefix,
                1000,
                page_token.as_deref(),
                delimiter,
            );
            let mut req = tonic::Request::new(req_bytes);
            self.attach_headers(&mut req, &token, false, None);

            let path = PathAndQuery::from_static(LIST_OBJECTS_PATH);
            let resp = grpc.unary(req, path, RawBytesCodec).await.map_err(|s| {
                format!(
                    "ListObjects failed for prefix '{clean_prefix}' ({}): {}",
                    s.code(),
                    s.message()
                )
            })?;
            let page = decode_list_objects_response(&resp.into_inner())?;
            all.objects.extend(page.objects);
            all.prefixes.extend(page.prefixes);
            if let Some(next_tok) = page.next_page_token.filter(|t| !t.is_empty()) {
                page_token = Some(next_tok);
            } else {
                break;
            }
        }

        Ok(all)
    }
}
