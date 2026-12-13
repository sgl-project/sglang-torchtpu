//! Balance streams by active load and release capacity when a stream ends.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Data streams prefer the least busy ready channel. Control calls only rotate.
pub(super) struct ChannelBalancer {
    active: Arc<[AtomicUsize]>,
    next: AtomicUsize,
}

impl ChannelBalancer {
    pub(super) fn new(count: usize) -> Self {
        Self {
            active: (0..count).map(|_| AtomicUsize::new(0)).collect(),
            next: AtomicUsize::new(0),
        }
    }

    pub(super) fn pick(&self) -> ChannelGuard {
        self.pick_where(|_| true).expect("TLS pool is nonempty")
    }

    /// Rotate the starting point to distribute ties across eligible channels.
    pub(super) fn pick_where(&self, eligible: impl Fn(usize) -> bool) -> Option<ChannelGuard> {
        let count = self.active.len();
        if count == 0 {
            return None;
        }
        let start = self.pick_round_robin();
        let index = (start..count)
            .chain(0..start)
            .filter(|&i| eligible(i))
            .min_by_key(|&i| self.active[i].load(Ordering::Relaxed))?;
        self.active[index].fetch_add(1, Ordering::Relaxed);
        Some(ChannelGuard {
            active: self.active.clone(),
            index,
            generation: 0,
        })
    }

    pub(super) fn pick_round_robin(&self) -> usize {
        self.next.fetch_add(1, Ordering::Relaxed) % self.active.len()
    }

    #[cfg(test)]
    pub(super) fn active_streams(&self) -> usize {
        self.active.iter().map(|n| n.load(Ordering::Relaxed)).sum()
    }
}

/// Count a stream until it completes, fails or is cancelled.
pub(super) struct ChannelGuard {
    active: Arc<[AtomicUsize]>,
    index: usize,
    /// Which channel generation of the slot the stream was started on (DirectPath slots
    /// are replaced in place); 0 for pools whose channels never change.
    generation: u64,
}

impl ChannelGuard {
    pub(super) fn index(&self) -> usize {
        self.index
    }

    pub(super) fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn with_generation(mut self, generation: u64) -> Self {
        self.generation = generation;
        self
    }
}

impl Drop for ChannelGuard {
    fn drop(&mut self) {
        self.active[self.index].fetch_sub(1, Ordering::Relaxed);
    }
}

#[test]
fn released_channels_rejoin_rotation() {
    let pool = ChannelBalancer::new(3);
    let first = pool.pick();
    let second = pool.pick();
    let third = pool.pick();
    let mut used = [first.index(), second.index(), third.index()];
    used.sort_unstable();
    assert_eq!(used, [0, 1, 2]);
    let freed = second.index();
    drop(second);
    assert_eq!(pool.pick().index(), freed);
}
