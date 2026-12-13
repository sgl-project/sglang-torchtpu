//! Classify stream failures and share jittered backoff across object operations.

use std::sync::atomic::Ordering;
use std::time::Duration;

use tonic::client::Grpc;
use tonic::transport::Channel;

use super::GcsClient;
use crate::messages::{decode_grpc_status_redirect, DecodedRedirectError};
use crate::transport::{DataChannel, Operation};

/// The final read or write attempt switches to TLS after a DirectPath transport failure.
pub(super) const STREAM_ATTEMPTS: usize = 4;

// Initial and maximum backoff in milliseconds, before jitter.
pub(super) const EXISTS_BACKOFF_MS: (u64, u64) = (20, 100);
pub(super) const ADMIN_BACKOFF_MS: (u64, u64) = (100, 1000);
const RESOURCE_EXHAUSTED_PAUSE_MS: (u64, u64) = (250, 1000);
const STREAM_BACKOFF_MS: (u64, u64) = (20, 200);

/// Statuses worth another attempt (`Unknown` is how tonic reports a transport error such as a
/// reset connection); anything else (NotFound, PermissionDenied,
/// InvalidArgument, ...) would fail again and returns at once.
pub(super) fn is_retryable(code: tonic::Code) -> bool {
    use tonic::Code::*;
    matches!(
        code,
        Unavailable | Aborted | Internal | DeadlineExceeded | ResourceExhausted | Unknown
    )
}

/// Jittered pause before retry number `attempt` (0-based): `min_ms` doubling per attempt up to
/// `max_ms`, plus a random share of that delay.
pub(super) async fn retry_pause(attempt: usize, (min_ms, max_ms): (u64, u64)) {
    let delay = (min_ms << attempt.min(16)).min(max_ms) as f64;
    let jitter = crate::transport::random_fraction();
    tokio::time::sleep(Duration::from_secs_f64(delay * (1.0 + jitter) / 1000.0)).await;
}

/// The decision `GcsClient::retry_stream` returns for a failed attempt.
pub(super) enum RetryAction {
    Redirect(DecodedRedirectError),
    Retry,
    GiveUp,
}

impl GcsClient {
    /// A failed channel pick consumes one attempt. Retry DirectPath readiness
    /// failures on TLS, and surface the last error when the budget runs out.
    pub(super) async fn ready_stream(
        &self,
        op: Operation,
        attempt: usize,
        prefer_tls: &mut bool,
    ) -> Result<Option<(DataChannel<'_>, Grpc<Channel>)>, String> {
        let channel = self.state.transport.data_channel(op, *prefer_tls);
        match channel.ready().await {
            Ok(grpc) => Ok(Some((channel, grpc))),
            Err(e) if attempt + 1 == STREAM_ATTEMPTS => Err(e),
            Err(_) => {
                *prefer_tls |= channel.is_directpath();
                Ok(None)
            }
        }
    }

    /// Per-second quota throttling needs a longer pause than a transport failure.
    pub(super) async fn wait_for_quota(&self, attempt: usize) {
        self.state
            .telemetry
            .quota_retries
            .fetch_add(1, Ordering::Relaxed);
        retry_pause(attempt, RESOURCE_EXHAUSTED_PAUSE_MS).await;
    }

    /// Decide whether to retry a failed read or write.
    ///
    /// Keep redirects local to this object. Release the channel before any backoff.
    pub(super) async fn retry_stream(
        &self,
        status: &tonic::Status,
        attempt: usize,
        channel: DataChannel<'_>,
        prefer_tls: &mut bool,
    ) -> RetryAction {
        if !status.details().is_empty() {
            if let Some(redirect) = decode_grpc_status_redirect(status.details()) {
                return RetryAction::Redirect(redirect);
            }
        }
        let quota = status.code() == tonic::Code::ResourceExhausted;
        channel.report_failure(status);
        let last_retry = attempt + 2 == STREAM_ATTEMPTS && channel.is_directpath();
        drop(channel);
        if is_retryable(status.code()) && attempt + 1 < STREAM_ATTEMPTS {
            if quota {
                // Throttling, not a channel problem: stay on the channel kind, wait it out.
                self.wait_for_quota(attempt).await;
            } else {
                *prefer_tls |= last_retry;
                retry_pause(attempt, STREAM_BACKOFF_MS).await;
            }
            return RetryAction::Retry;
        }
        RetryAction::GiveUp
    }
}
