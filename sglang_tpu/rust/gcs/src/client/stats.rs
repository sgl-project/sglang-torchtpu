//! All clones of a GCS client share the same counters and snapshots.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use super::GcsClient;

#[derive(Default)]
pub(super) struct ClientTelemetry {
    /// Operations that failed after retries and routing redirects.
    pub(super) read_failures: AtomicU64,
    pub(super) write_failures: AtomicU64,
    pub(super) exists_failures: AtomicU64,
    /// RESOURCE_EXHAUSTED replies that were waited out and retried.
    pub(super) quota_retries: AtomicU64,
}

impl GcsClient {
    pub fn stats(&self) -> BTreeMap<String, u64> {
        let state = &self.state;
        let telemetry = &state.telemetry;
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        [
            ("read_failures", load(&telemetry.read_failures)),
            ("write_failures", load(&telemetry.write_failures)),
            ("exists_failures", load(&telemetry.exists_failures)),
            ("quota_retries", load(&telemetry.quota_retries)),
        ]
        .into_iter()
        .chain(state.transport.stats())
        .map(|(name, value)| (name.to_owned(), value))
        .collect()
    }
}
