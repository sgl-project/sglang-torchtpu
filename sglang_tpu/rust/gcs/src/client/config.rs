//! Fixed settings of a client. The plugin sets no per-client tuning knobs: the values
//! below are the measured ones. Tests override fields on the built client.

use std::time::Duration;

/// Reads in flight per client, shared by every concurrent read call.
pub(super) const PAGE_READ_CONCURRENCY: usize = 32;
const META_CACHE_TTL_MS: u64 = 30_000;
const OPERATION_TIMEOUT_MS: u64 = 120_000;

pub(super) struct ClientConfig {
    pub(super) page_read_concurrency: usize,
    /// The CPU count clamped to 8..=32.
    pub(super) tokio_threads: usize,
    pub(super) operation_timeout: Duration,
    pub(super) meta_cache_ttl_ms: u64,
    pub(super) tail_hedge: bool,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            page_read_concurrency: PAGE_READ_CONCURRENCY,
            tokio_threads: std::thread::available_parallelism()
                .map(|n| n.get().clamp(8, 32))
                .unwrap_or(16),
            operation_timeout: Duration::from_millis(OPERATION_TIMEOUT_MS),
            meta_cache_ttl_ms: META_CACHE_TTL_MS,
            tail_hedge: true,
        }
    }
}
