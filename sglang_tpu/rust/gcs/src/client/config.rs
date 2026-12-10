//! Fixed settings of a client. The plugin sets no per-client tuning knobs: the values
//! below are the measured ones. Tests override fields on the built client.

use std::time::Duration;

/// Reads in flight per client, shared by every concurrent read call.
pub(super) const PAGE_READ_CONCURRENCY: usize = 32;
const META_CACHE_TTL_MS: u64 = 30_000;
/// One list, delete, create or metadata call.
const OPERATION_TIMEOUT_MS: u64 = 120_000;
/// One batch call of page reads or writes, from the call to its return: the wait for a
/// slot, retries and hedges included. A healthy batch takes well under a second. The
/// HiCache controller waits 60 s for its storage threads when it stops them (a cache
/// flush does), and each thread is waiting on batch calls that started together, so this
/// must stay well below that.
const PAGE_BATCH_TIMEOUT_MS: u64 = 30_000;
/// One batch call of existence probes. A lookup makes a few of these in a row.
const PROBE_BATCH_TIMEOUT_MS: u64 = 10_000;

pub(super) struct ClientConfig {
    pub(super) page_read_concurrency: usize,
    /// The CPU count clamped to 8..=32.
    pub(super) tokio_threads: usize,
    pub(super) operation_timeout: Duration,
    pub(super) page_batch_timeout: Duration,
    pub(super) probe_batch_timeout: Duration,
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
            page_batch_timeout: Duration::from_millis(PAGE_BATCH_TIMEOUT_MS),
            probe_batch_timeout: Duration::from_millis(PROBE_BATCH_TIMEOUT_MS),
            meta_cache_ttl_ms: META_CACHE_TTL_MS,
            tail_hedge: true,
        }
    }
}
