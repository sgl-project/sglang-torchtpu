//! Delete live GCS objects by name.

use super::{concurrency, GcsClient};
use crate::messages::{encode_object_request, DELETE_OBJECT_PATH};

/// Limit concurrent deletes per batch to reduce GC interference with reads.
const DELETE_CONCURRENCY: usize = 64;

impl GcsClient {
    pub fn batch_delete(&self, keys: Vec<String>) -> (usize, Option<String>) {
        self.runtime.block_on(self.batch_delete_async(keys))
    }

    /// Count deleted and already absent objects, and return the first failure.
    pub async fn batch_delete_async(&self, keys: Vec<String>) -> (usize, Option<String>) {
        let jobs = keys.into_iter().map(|key| {
            let client = self.clone();
            async move { client.delete_object(&key).await }
        });
        let result = concurrency::run_concurrently(DELETE_CONCURRENCY, jobs).await;
        let deleted = result.values.len() - result.failures;
        (deleted, result.first_error)
    }

    async fn delete_object(&self, key: &str) -> Result<(), String> {
        // Use the exact listed name. Trimming it could target another object.
        let delete = self.control_rpc(
            DELETE_OBJECT_PATH,
            encode_object_request(&self.state.canonical_bucket, key),
            |_| Ok(()),
        );
        match tokio::time::timeout(self.state.operation_timeout, delete)
            .await
            .map_err(|_| format!("GCS delete of {key} exceeded the operation deadline"))?
        {
            Ok(()) => Ok(()),
            Err(s) if s.code() == tonic::Code::NotFound => Ok(()),
            Err(s) => Err(format!(
                "DeleteObject failed for {key} ({}): {}",
                s.code(),
                s.message()
            )),
        }
    }
}
