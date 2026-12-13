//! Shared ALTS channels for GCS reads and writes.
//!
//! Each operation selects a channel eligible for its route or falls back to TLS.
//! Discovery replaces failed or retired channels in place. In-flight streams
//! keep their original channel until they finish.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use tonic::transport::Channel;

use super::{
    dialer::Dialer,
    discovery::{Routes, XdsSource},
};
use crate::transport::{channel_pool::ChannelBalancer, DataChannel, Operation};

// Stagger endpoint discovery across ranks by up to 20%.
const REFRESH_INTERVAL: Duration = Duration::from_secs(15);
const REFRESH_JITTER: f64 = 0.2;
// Replace a slot after repeated failures within one round or across consecutive rounds.
const FAILURE_THRESHOLD: u32 = 2;
const MAX_BACKEND_BACKOFF: Duration = Duration::from_secs(300);
// Require a majority of failures in a sufficiently large round to suspect the handshaker.
const MIN_DIALS_FOR_FAILURE_DETECTION: usize = 4;

struct BackendChannel {
    channel: Channel,
    addr: SocketAddr,
}

#[derive(Default)]
struct Slot {
    chan: RwLock<Option<BackendChannel>>,
    /// Bumped whenever a channel is installed; failures reported for an older generation
    /// (a stream that outlived its replaced channel) are ignored.
    generation: AtomicU64,
    /// Milliseconds on the pool clock until which the slot is not picked; 0 when healthy.
    cooldown_until_ms: AtomicU64,
    /// Failed stream opens since the last reconcile.
    failures: AtomicU32,
    /// Consecutive reconciles that saw a lone failure on this slot; owned by `evict`.
    strikes: AtomicU32,
    missing_last_round: AtomicBool,
}

impl Slot {
    fn install(&self, backend: BackendChannel) {
        let mut current = self.chan.write().unwrap();
        self.missing_last_round.store(false, Ordering::Relaxed);
        self.failures.store(0, Ordering::Relaxed);
        self.strikes.store(0, Ordering::Relaxed);
        self.cooldown_until_ms.store(0, Ordering::Relaxed);
        self.generation.fetch_add(1, Ordering::Relaxed);
        *current = Some(backend);
    }
}

#[derive(Default)]
pub(in crate::transport) struct DirectPathCounters {
    pub dials_failed: AtomicU64,
    pub discovery_errors: AtomicU64,
    pub tls_fallback_picks: AtomicU64,
}

pub(in crate::transport) struct DirectPathPool {
    slots: Vec<Slot>,
    balancer: ChannelBalancer,
    started: Instant,
    /// Backends to skip when choosing a dial target, with the time the skip ends and the
    /// number of consecutive failures.
    avoided: Mutex<HashMap<SocketAddr, (Instant, u32)>>,
    /// Whether the last discovery round failed, to log transitions once.
    discovery_failing: AtomicBool,
    /// The bucket reported no DirectPath backends; logged on the transition only.
    no_backends: AtomicBool,
    routes: RwLock<Routes>,
    pub counters: DirectPathCounters,
}

impl DirectPathPool {
    pub fn new(slots: usize) -> Self {
        Self {
            slots: (0..slots).map(|_| Slot::default()).collect(),
            balancer: ChannelBalancer::new(slots),
            started: Instant::now(),
            avoided: Mutex::default(),
            discovery_failing: Default::default(),
            no_backends: Default::default(),
            routes: RwLock::default(),
            counters: DirectPathCounters::default(),
        }
    }

    /// A pool whose slots already hold the given channels (tests).
    #[cfg(test)]
    pub fn fixed(channels: Vec<Channel>) -> Self {
        let pool = Self::new(channels.len());
        for (slot, channel) in pool.slots.iter().zip(channels) {
            slot.install(BackendChannel {
                channel,
                addr: "127.0.0.1:1".parse().unwrap(),
            });
        }
        let addr = "127.0.0.1:1".parse().unwrap();
        let mut routes = pool.routes.write().unwrap();
        routes.read.endpoints.insert(addr);
        routes.write.endpoints.insert(addr);
        drop(routes);
        pool
    }

    fn now_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64 + 1
    }

    /// Count only channels available for at least one operation.
    pub fn live(&self) -> usize {
        let routes = self.routes.read().unwrap();
        let now = self.now_ms();
        self.slots
            .iter()
            .filter(|s| {
                s.cooldown_until_ms.load(Ordering::Relaxed) <= now
                    && s.chan
                        .read()
                        .unwrap()
                        .as_ref()
                        .is_some_and(|c| routes.contains(&c.addr))
            })
            .count()
    }

    /// Select a channel and its header from one routing snapshot. Recheck the
    /// address after balancing because a dial can replace a slot concurrently.
    pub fn pick(&self, op: Operation) -> Option<DataChannel<'_>> {
        let routes = self.routes.read().unwrap();
        let route = match op {
            Operation::Read => &routes.read,
            Operation::Write => &routes.write,
        };
        let now = self.now_ms();
        let eligible = |backend: &BackendChannel| route.endpoints.contains(&backend.addr);
        let pick = || {
            let guard = self.balancer.pick_where(|i| {
                let slot = &self.slots[i];
                slot.cooldown_until_ms.load(Ordering::Relaxed) <= now
                    && slot.chan.read().unwrap().as_ref().is_some_and(eligible)
            })?;
            let slot = &self.slots[guard.index()];
            let current = slot.chan.read().unwrap();
            let channel = current.as_ref().filter(|b| eligible(b))?.channel.clone();
            Some(DataChannel {
                channel,
                guard: guard.with_generation(slot.generation.load(Ordering::Relaxed)),
                pool: Some(self),
                header: route.header.clone(),
            })
        };
        let channel = pick();
        if channel.is_none() {
            self.counters
                .tls_fallback_picks
                .fetch_add(1, Ordering::Relaxed);
        }
        channel
    }

    /// Reports a failed stream open on the channel a stream started on. A report for a
    /// channel that has since been replaced says nothing about the new one and is dropped.
    pub fn mark_failed(&self, index: usize, generation: u64) {
        let slot = &self.slots[index];
        // A replacement takes the write lock, so the check and the accounting cannot straddle it.
        let _installed = slot.chan.read().unwrap();
        if slot.generation.load(Ordering::Relaxed) != generation {
            return;
        }
        slot.failures.fetch_add(1, Ordering::Relaxed);
        // Reconciliation can clear a lone failure before this fallback expires.
        let cooldown = REFRESH_INTERVAL * 2;
        slot.cooldown_until_ms.store(
            self.now_ms() + cooldown.as_millis() as u64,
            Ordering::Relaxed,
        );
    }

    fn avoid(&self, addr: SocketAddr) {
        let mut map = self.avoided.lock().unwrap();
        let entry = map.entry(addr).or_insert((Instant::now(), 0));
        entry.1 += 1;
        let initial_backoff = REFRESH_INTERVAL * 2;
        let wait = (initial_backoff * 2u32.saturating_pow(entry.1 - 1)).min(MAX_BACKEND_BACKOFF);
        entry.0 = Instant::now() + wait;
    }

    fn is_avoided(&self, addr: &SocketAddr) -> bool {
        self.avoided
            .lock()
            .unwrap()
            .get(addr)
            .is_some_and(|(until, _)| *until > Instant::now())
    }

    /// Empties the slots that must go: a backend that was missing from two consecutive
    /// endpoint sets, or a channel with repeated failed stream opens.
    fn evict(&self, routes: &Routes) {
        let mut failing_backends = HashSet::new();
        for (i, slot) in self.slots.iter().enumerate() {
            let mut guard = slot.chan.write().unwrap();
            let Some(current) = guard.as_ref() else {
                continue;
            };
            // Read under the write lock so a concurrent `mark_failed` lands in this period or the next.
            let failures = slot.failures.swap(0, Ordering::Relaxed);
            // Two failures in one period, or one in each of two consecutive periods (the
            // cooldown keeps a failed slot from collecting a second failure in one period).
            let strikes = if failures == 0 {
                slot.strikes.store(0, Ordering::Relaxed);
                0
            } else {
                slot.strikes.fetch_add(1, Ordering::Relaxed) + 1
            };
            let failing = failures >= FAILURE_THRESHOLD || strikes >= FAILURE_THRESHOLD;
            if failing {
                failing_backends.insert(current.addr);
            }
            let missing = !routes.dial_targets(i).contains(&current.addr);
            let was_missing = slot.missing_last_round.swap(missing, Ordering::Relaxed);
            if failing || (missing && was_missing) {
                *guard = None;
                // Late failures from streams on the evicted channel are then dropped.
                slot.generation.fetch_add(1, Ordering::Relaxed);
            } else if failures > 0 {
                // A lone failure: the channel stays and rejoins the rotation.
                slot.cooldown_until_ms.store(0, Ordering::Relaxed);
            }
        }
        for addr in failing_backends {
            self.avoid(addr);
        }
        // The failure count outlives the avoidance window so repeated failures keep
        // doubling it; it is forgotten when the backend leaves the endpoint set or dials.
        self.avoided
            .lock()
            .unwrap()
            .retain(|addr, _| routes.contains(addr));
    }

    /// Reuse healthy channels and spread new dials across the least-used
    /// eligible backends. HashSet iteration randomizes ties across clients.
    fn dial_plan(&self, routes: &Routes) -> Vec<(usize, SocketAddr)> {
        self.evict(routes);
        let mut uses = HashMap::<SocketAddr, usize>::new();
        for slot in &self.slots {
            if let Some(c) = slot.chan.read().unwrap().as_ref() {
                *uses.entry(c.addr).or_default() += 1;
            }
        }
        let mut plan = Vec::new();
        for (i, slot) in self.slots.iter().enumerate() {
            if slot.chan.read().unwrap().is_some() {
                continue;
            }
            let targets = routes.dial_targets(i);
            if let Some(&addr) = targets
                .iter()
                .min_by_key(|a| (self.is_avoided(a), uses.get(*a).copied().unwrap_or(0)))
            {
                *uses.entry(addr).or_default() += 1;
                plan.push((i, addr));
            }
        }
        plan
    }

    async fn reconcile(&self, dialer: &Dialer, routes: Routes) {
        let plan = self.dial_plan(&routes);
        *self.routes.write().unwrap() = routes;
        let results =
            futures_util::future::join_all(plan.into_iter().map(|(i, addr)| async move {
                let result = dialer.dial(addr).await.map(|channel| {
                    self.slots[i].install(BackendChannel { channel, addr });
                    self.avoided.lock().unwrap().remove(&addr);
                });
                (addr, result)
            }))
            .await;
        let failed: Vec<_> = results
            .iter()
            .filter_map(|(a, r)| r.as_ref().err().map(|e| (*a, e)))
            .collect();
        self.counters
            .dials_failed
            .fetch_add(failed.len() as u64, Ordering::Relaxed);
        if let Some((_, first_error)) = failed.first() {
            eprintln!(
                "GCS DirectPath: {} of {} dials failed (first: {first_error})",
                failed.len(),
                results.len()
            );
            let handshaker_to_blame = results.len() >= MIN_DIALS_FOR_FAILURE_DETECTION
                && failed.len() * 2 > results.len();
            if !handshaker_to_blame {
                // Once per backend: several slots dialing one backend are one failure.
                for addr in failed.iter().map(|(a, _)| *a).collect::<HashSet<_>>() {
                    self.avoid(addr);
                }
            }
        }
    }

    /// One discovery round: ask the control plane, record the RLS data, reconcile the slots.
    pub(super) async fn refresh(&self, source: &XdsSource, dialer: &Dialer) {
        match source.discover().await {
            Ok(found) => {
                if self.discovery_failing.swap(false, Ordering::Relaxed) {
                    eprintln!("GCS DirectPath discovery recovered");
                }
                let empty = found.read.endpoints.is_empty() && found.write.endpoints.is_empty();
                if !self.no_backends.swap(empty, Ordering::Relaxed) && empty {
                    eprintln!("GCS DirectPath: both routes use TLS");
                }
                self.reconcile(dialer, found).await;
            }
            Err(e) => {
                self.counters
                    .discovery_errors
                    .fetch_add(1, Ordering::Relaxed);
                // Log once per outage and count every failed discovery round.
                if !self.discovery_failing.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "GCS DirectPath discovery failed ({e}); {}",
                        if self.live() > 0 {
                            "keeping current channels"
                        } else {
                            "using TLS"
                        }
                    );
                }
            }
        }
    }

    /// Stagger refreshes until the owning transport drops the task.
    pub(super) async fn run_refresh(self: Arc<Self>, source: XdsSource, dialer: Dialer) {
        loop {
            let jitter = crate::transport::random_fraction() * REFRESH_JITTER;
            tokio::time::sleep(REFRESH_INTERVAL.mul_f64(1.0 + jitter)).await;
            self.refresh(&source, &dialer).await;
        }
    }
}

#[cfg(test)]
#[path = "tests/pool.rs"]
mod tests;
