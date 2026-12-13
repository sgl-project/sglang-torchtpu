// The HiCache L3 client transfers pages through caller-owned buffers and
// uses DirectPath (ALTS) and TLS channels for `google.storage.v2.Storage`.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Semaphore;

use crate::messages::canonical_bucket_name;
use crate::transport::GcsTransport;

mod concurrency;
mod control;
mod delete;
mod exists;
mod list;
mod read;
mod read_target;
mod retry;
mod stats;
#[cfg(test)]
mod tests;
mod write;

use stats::ClientTelemetry;

/// Page reads in flight across all restores sharing this client.
const READ_CONCURRENCY: usize = 64;
/// Deadline for one page read or existence check, including retries.
const READ_TIMEOUT: Duration = Duration::from_secs(10);
/// Whole-prompt read deadline, including time waiting for read permits.
const READ_BATCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Deadline for a write, delete or listing, including retries.
const OPERATION_TIMEOUT: Duration = Duration::from_secs(120);

// Size the Tokio runtime from available CPUs, independently of channel count.
const MIN_WORKER_THREADS: usize = 8;
const MAX_WORKER_THREADS: usize = 32;
const DEFAULT_WORKER_THREADS: usize = 16;

/// Page ids, layer base addresses, bytes per layer page and pool capacity.
pub type PageGroup = (Vec<usize>, Vec<usize>, Vec<usize>, usize);

struct GcsClientState {
    appendable: bool,
    canonical_bucket: String,
    transport: GcsTransport,
    operation_timeout: Duration,
    read_timeout: Duration,
    read_batch_timeout: Duration,
    /// In-flight read budget shared by every concurrent read call of this client.
    read_budget: Semaphore,
    telemetry: ClientTelemetry,
}

impl GcsClientState {
    /// The one place a client's state is assembled; production and tests both call it.
    fn new(canonical_bucket: String, appendable: bool, transport: GcsTransport) -> Self {
        Self {
            canonical_bucket,
            appendable,
            transport,
            operation_timeout: OPERATION_TIMEOUT,
            read_timeout: READ_TIMEOUT,
            read_batch_timeout: READ_BATCH_TIMEOUT,
            read_budget: Semaphore::new(READ_CONCURRENCY),
            telemetry: ClientTelemetry::default(),
        }
    }
}

#[derive(Clone)]
pub struct GcsClient {
    state: Arc<GcsClientState>,
    runtime: Arc<tokio::runtime::Runtime>,
}

impl GcsClient {
    pub fn new(bucket: &str, num_channels: usize, appendable: bool) -> Result<Self, String> {
        let clean_bucket = crate::messages::normalize_bucket(bucket);
        if clean_bucket.is_empty() {
            return Err("Bucket name cannot be empty".to_string());
        }
        let runtime = Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(
                    std::thread::available_parallelism()
                        .map(|n| n.get().clamp(MIN_WORKER_THREADS, MAX_WORKER_THREADS))
                        .unwrap_or(DEFAULT_WORKER_THREADS),
                )
                .enable_all()
                .thread_name("sglang-gcs-client")
                .build()
                .map_err(|e| format!("Failed to build Tokio runtime: {e}"))?,
        );

        let canonical_bucket = canonical_bucket_name(clean_bucket);
        let transport = runtime.block_on(GcsTransport::connect(
            &canonical_bucket,
            appendable,
            num_channels,
        ))?;
        let state = Arc::new(GcsClientState::new(canonical_bucket, appendable, transport));
        Ok(Self { state, runtime })
    }

    #[inline]
    pub fn normalize_key(key: &str) -> &str {
        key.trim().trim_start_matches('/')
    }
}

impl GcsClientState {
    fn build_request_params_header(&self, appendable: bool, routing_token: Option<&str>) -> String {
        let mut s = format!("bucket={}", self.canonical_bucket);
        if appendable {
            s.push_str("&appendable=true");
        }
        if let Some(rt) = routing_token.filter(|t| !t.is_empty()) {
            s.push_str("&routing_token=");
            s.push_str(rt);
        }
        s
    }

    fn attach_headers<T>(
        &self,
        req: &mut tonic::Request<T>,
        token: &str,
        appendable: bool,
        routing_token: Option<&str>,
    ) -> Result<(), String> {
        crate::transport::authorize(req, token)?;
        let params = self.build_request_params_header(appendable, routing_token);
        let value = params
            .parse()
            .map_err(|_| "Invalid GCS request parameters")?;
        req.metadata_mut().insert("x-goog-request-params", value);
        Ok(())
    }
}
