//! Object existence checks and metadata lookup for write verification.

use std::sync::atomic::Ordering;

use super::{concurrency, GcsClient};
use crate::messages::GET_OBJECT_PATH;
use crate::messages::{decode_object_meta, encode_object_request, ObjectMeta};

/// Maximum concurrent GetObject metadata requests per batch.
const EXISTS_CONCURRENCY: usize = 1024;

impl GcsClient {
    /// Per key: Some(true) stored, Some(false) not stored, None when the existence check failed.
    pub fn batch_exists(&self, keys: Vec<String>) -> Vec<Option<bool>> {
        if keys.is_empty() {
            return Vec::new();
        }
        let jobs = keys.into_iter().map(|key| {
            let client = self.clone();
            async move {
                client
                    .get_object_metadata(&key)
                    .await
                    .map(|meta| meta.is_some_and(|m| m.is_complete(client.state.appendable)))
            }
        });
        let result = self
            .runtime
            .block_on(concurrency::run_concurrently(EXISTS_CONCURRENCY, jobs));
        if let Some(error) = result.first_error {
            eprintln!(
                "GCS existence check failed, reporting it unknown (first error of this batch): {error}"
            );
        }
        result.values
    }

    /// NotFound is a cache miss. A failed check remains distinguishable from a miss.
    pub(super) async fn get_object_metadata(
        &self,
        key: &str,
    ) -> Result<Option<ObjectMeta>, String> {
        let key = Self::normalize_key(key);
        let lookup = self.control_rpc(
            GET_OBJECT_PATH,
            encode_object_request(&self.state.canonical_bucket, key),
            |bytes| decode_object_meta(bytes).map_err(tonic::Status::unavailable),
        );
        match tokio::time::timeout(self.state.read_timeout, lookup)
            .await
            .unwrap_or_else(|_| Err(tonic::Status::deadline_exceeded("deadline exceeded")))
        {
            Ok(meta) => Ok(Some(meta)),
            Err(status) if status.code() == tonic::Code::NotFound => Ok(None),
            Err(status) => {
                self.state
                    .telemetry
                    .exists_failures
                    .fetch_add(1, Ordering::Relaxed);
                Err(format!(
                    "GetObject failed for {key} ({}): {}",
                    status.code(),
                    status.message()
                ))
            }
        }
    }
}
