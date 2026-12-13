//! Shared unary RPCs for metadata, listing and deletion.

use bytes::Bytes;
use http::uri::PathAndQuery;

use super::retry::{is_retryable, retry_pause, ADMIN_BACKOFF_MS, EXISTS_BACKOFF_MS};
use super::GcsClient;
use crate::messages::GET_OBJECT_PATH;
use crate::wire::RawBytesCodec;

/// All unary calls get up to two retries inside the operation deadline.
/// Interactive existence checks use shorter delays than GC listing and deletion.
const CONTROL_RETRIES: usize = 2;

impl GcsClient {
    /// Decode inside the retry loop so a malformed response retains its operation's status.
    pub(super) async fn control_rpc<T>(
        &self,
        path: &'static str,
        body: Bytes,
        decode: impl Fn(&[u8]) -> Result<T, tonic::Status>,
    ) -> Result<T, tonic::Status> {
        let mut attempt = 0;
        loop {
            let result = self
                .control_rpc_once(path, body.clone())
                .await
                .and_then(|bytes| decode(&bytes));
            match result {
                Err(status) if attempt < CONTROL_RETRIES && is_retryable(status.code()) => {
                    if path != GET_OBJECT_PATH {
                        retry_pause(attempt, ADMIN_BACKOFF_MS).await;
                    } else if status.code() == tonic::Code::ResourceExhausted {
                        self.wait_for_quota(attempt).await;
                    } else {
                        retry_pause(attempt, EXISTS_BACKOFF_MS).await;
                    }
                    attempt += 1;
                }
                result => return result,
            }
        }
    }

    /// Obtain fresh credentials and a ready control channel on each attempt.
    async fn control_rpc_once(
        &self,
        path: &'static str,
        body: Bytes,
    ) -> Result<Bytes, tonic::Status> {
        let token = self
            .state
            .transport
            .get_token()
            .await
            .map_err(tonic::Status::unavailable)?;
        let mut grpc = tonic::client::Grpc::new(self.state.transport.control_channel());
        grpc.ready()
            .await
            .map_err(|e| tonic::Status::unavailable(format!("Control channel not ready: {e}")))?;
        let mut req = tonic::Request::new(body);
        self.state
            .attach_headers(&mut req, &token, false, None)
            .map_err(tonic::Status::invalid_argument)?;
        let response = grpc
            .unary(req, PathAndQuery::from_static(path), RawBytesCodec)
            .await?;
        Ok(response.into_inner())
    }
}
