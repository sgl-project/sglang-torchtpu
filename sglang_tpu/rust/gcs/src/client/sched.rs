//! Read scheduling for page restores: which channel a read starts on and when a slow read
//! gets a second copy.
//!
//! Measured on single-host TP8 restores (see the README): a stream open stalls when round
//! robin stacks reads on one channel, and the slowest of ~128 reads per rank sets the
//! restore time, so reads start on the least-active channel and the last stragglers of a
//! batch are re-issued on a second stream. Failed reads count as finished but only
//! successful ones give latency samples.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// A read is hedged once it has run for `HEDGE_AFTER_MEDIAN_MULTIPLE` times the median
/// latency of the reads of its batch that already finished.
const HEDGE_LATENCY_PERCENTILE: u64 = 50;
const HEDGE_AFTER_MEDIAN_MULTIPLE: u64 = 2;
/// The hedge timer starts once about this share of the batch has finished (rounded down), and at least
/// `HEDGE_MIN_FINISHED_READS` reads have, so the median means something.
const HEDGE_MIN_FINISHED_PERCENT: usize = 90;
const HEDGE_MIN_FINISHED_READS: usize = 4;
/// At most this share of a batch is duplicated (never fewer than `HEDGE_MIN_BUDGET`),
/// which bounds the extra GCS egress to about this share of the batch's bytes.
const HEDGE_MAX_PERCENT: usize = 10;
const HEDGE_MIN_BUDGET: usize = 2;
/// How often a running read re-checks the hedge timer; the median moves as reads finish.
const HEDGE_POLL_INTERVAL: Duration = Duration::from_millis(3);

/// Active reads per channel of one pool; a read counts from channel pick until the guard drops.
pub(super) type ChannelLoad = Arc<Vec<AtomicUsize>>;

pub(super) fn new_channel_load(channels: usize) -> ChannelLoad {
    Arc::new((0..channels).map(|_| AtomicUsize::new(0)).collect())
}

pub(super) struct ChannelGuard {
    load: ChannelLoad,
    index: usize,
}

impl ChannelGuard {
    pub(super) fn index(&self) -> usize {
        self.index
    }
}

impl Drop for ChannelGuard {
    fn drop(&mut self) {
        self.load[self.index].fetch_sub(1, Ordering::Relaxed);
    }
}

/// Picks the channel with the fewest active reads. `rotor` rotates the scan start so ties
/// (an idle pool) still spread over all channels. The pool must not be empty.
pub(super) fn pick_least_active(load: &ChannelLoad, rotor: usize) -> ChannelGuard {
    let channels = load.len();
    let index = (0..channels)
        .map(|offset| (offset + rotor) % channels)
        .min_by_key(|&channel| load[channel].load(Ordering::Relaxed))
        .expect("channel pool is not empty");
    load[index].fetch_add(1, Ordering::Relaxed);
    ChannelGuard {
        load: load.clone(),
        index,
    }
}

/// Latencies of the finished reads of one batch, and the batch's hedge budget.
pub(super) struct BatchStats {
    finished_us: Mutex<Vec<u64>>,
    failed: AtomicUsize,
    hedged: AtomicUsize,
    max_hedges: usize,
    min_finished: usize,
}

impl BatchStats {
    /// None when a batch of `reads` can never hedge: fewer reads than the finished count
    /// the timer waits for.
    pub(super) fn new(reads: usize) -> Option<Self> {
        let min_finished = (reads * HEDGE_MIN_FINISHED_PERCENT / 100).max(HEDGE_MIN_FINISHED_READS);
        (min_finished < reads).then(|| Self {
            finished_us: Mutex::new(Vec::with_capacity(reads)),
            failed: AtomicUsize::new(0),
            hedged: AtomicUsize::new(0),
            max_hedges: (reads * HEDGE_MAX_PERCENT / 100).max(HEDGE_MIN_BUDGET),
            min_finished,
        })
    }

    pub(super) fn record_finished(&self, latency: Duration) {
        self.finished_us
            .lock()
            .unwrap()
            .push(latency.as_micros() as u64);
    }

    /// A failed read counts as finished for the timer but gives no latency sample.
    pub(super) fn record_failed(&self) {
        self.failed.fetch_add(1, Ordering::Relaxed);
    }

    /// How long a read may run before it is hedged; None until enough reads finished.
    fn hedge_after(&self) -> Option<Duration> {
        let mut latencies = {
            let finished = self.finished_us.lock().unwrap();
            if finished.is_empty()
                || finished.len() + self.failed.load(Ordering::Relaxed) < self.min_finished
            {
                return None;
            }
            finished.clone()
        };
        latencies.sort_unstable();
        let percentile_index = (latencies.len() - 1) * HEDGE_LATENCY_PERCENTILE as usize / 100;
        Some(Duration::from_micros(
            latencies[percentile_index] * HEDGE_AFTER_MEDIAN_MULTIPLE,
        ))
    }

    /// Takes one of the batch's hedges; false once the budget is spent.
    fn take_hedge(&self) -> bool {
        if self.hedged.fetch_add(1, Ordering::Relaxed) < self.max_hedges {
            return true;
        }
        self.hedged.fetch_sub(1, Ordering::Relaxed);
        false
    }

    /// Resolves with a read-budget permit when a read started now should be duplicated: it
    /// has outlived the hedge timer, the batch has hedges left and the budget has a free
    /// slot. Keeps polling while the budget is full (a hedge never waits in the budget's
    /// queue) and pends forever once the batch's hedges are spent.
    pub(super) async fn hedge_due(&self, budget: &Arc<Semaphore>) -> OwnedSemaphorePermit {
        let started = std::time::Instant::now();
        loop {
            tokio::time::sleep(HEDGE_POLL_INTERVAL).await;
            if self
                .hedge_after()
                .is_none_or(|after| started.elapsed() < after)
            {
                continue;
            }
            let Ok(permit) = budget.clone().try_acquire_owned() else {
                continue;
            };
            if self.take_hedge() {
                return permit;
            }
            // Hand the slot back: this future stays pending while its read is in flight.
            drop(permit);
            std::future::pending::<()>().await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hedge_timer_waits_for_enough_finished_reads() {
        let stats = BatchStats::new(10).unwrap();
        for ms in 1..=8 {
            stats.record_finished(Duration::from_millis(ms));
        }
        assert_eq!(stats.hedge_after(), None, "8 of 10 is below 90%");
        stats.record_finished(Duration::from_millis(9));
        // Median of 1..=9 ms is 5 ms, hedged at twice that.
        assert_eq!(stats.hedge_after(), Some(Duration::from_millis(10)));
    }

    #[tokio::test]
    async fn a_spent_hedge_budget_does_not_hold_a_read_slot() {
        let stats = Arc::new(BatchStats::new(10).unwrap());
        while stats.take_hedge() {}
        for _ in 0..9 {
            stats.record_finished(Duration::from_millis(1));
        }
        let budget = Arc::new(Semaphore::new(1));
        let waiter = {
            let (stats, budget) = (stats.clone(), budget.clone());
            tokio::spawn(async move { stats.hedge_due(&budget).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(budget.available_permits(), 1);
        waiter.abort();
    }
}
