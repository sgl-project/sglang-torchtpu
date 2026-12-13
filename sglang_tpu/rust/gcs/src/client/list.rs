//! Full and paginated object listings by prefix.

use super::GcsClient;
use crate::messages::LIST_OBJECTS_PATH;
use crate::messages::{
    decode_list_objects_response, encode_list_objects_request, ListObjectsPage, ListedObject,
};

impl GcsClient {
    pub fn list_objects(&self, prefix: &str) -> Result<Vec<ListedObject>, String> {
        self.runtime.block_on(self.list_objects_async(prefix))
    }

    pub fn list_objects_page(
        &self,
        prefix: &str,
        page_token: Option<&str>,
    ) -> Result<ListObjectsPage, String> {
        self.runtime
            .block_on(self.list_objects_page_async(prefix, page_token))
    }

    /// One deadline covers every page and retry of the full listing.
    pub async fn list_objects_async(&self, prefix: &str) -> Result<Vec<ListedObject>, String> {
        let prefix = Self::normalize_key(prefix);
        let list = async {
            let mut objects = Vec::new();
            let mut token = None;
            loop {
                let page = self
                    .list_page_with_retries(prefix, token.as_deref())
                    .await?;
                objects.extend(page.objects);
                match page.next_page_token {
                    Some(next) => token = Some(next),
                    None => return Ok(objects),
                }
            }
        };
        tokio::time::timeout(self.state.operation_timeout, list)
            .await
            .map_err(|_| "GCS list operation deadline exceeded".to_string())?
    }

    /// Fetch one page with a fresh deadline covering all retries of this token.
    pub async fn list_objects_page_async(
        &self,
        prefix: &str,
        page_token: Option<&str>,
    ) -> Result<ListObjectsPage, String> {
        tokio::time::timeout(
            self.state.operation_timeout,
            self.list_page_with_retries(Self::normalize_key(prefix), page_token),
        )
        .await
        .map_err(|_| "GCS list page deadline exceeded".to_string())?
    }

    async fn list_page_with_retries(
        &self,
        prefix: &str,
        page_token: Option<&str>,
    ) -> Result<ListObjectsPage, String> {
        self.control_rpc(
            LIST_OBJECTS_PATH,
            encode_list_objects_request(&self.state.canonical_bucket, prefix, page_token),
            |bytes| decode_list_objects_response(bytes).map_err(tonic::Status::internal),
        )
        .await
        .map_err(|s| {
            format!(
                "ListObjects failed for prefix '{prefix}' ({}): {}",
                s.code(),
                s.message()
            )
        })
    }
}
