//! Bounded retention of the metadata cache.

use super::*;

const RETENTION_TEST_BOUND: usize = 16_384;

fn retention_client(
    state: Arc<RwLock<BTreeMap<String, Result<u64, tonic::Code>>>>,
    ttl_ms: u64,
) -> GcsClient {
    let mut client = test_client(ReadMode::Metadata(state));
    let inner = Arc::get_mut(&mut client.inner).unwrap();
    inner.meta_cache_ttl_ms = ttl_ms;
    inner.operation_timeout = Duration::from_secs(10);
    client
}

#[test]
fn metadata_retention_expired_answer_requeries_remote_metadata() {
    let state = Arc::new(RwLock::new(BTreeMap::from([("page".into(), Ok(4))])));
    let client = retention_client(state.clone(), 25);
    assert_eq!(client.batch_exists(vec!["page".into()]), vec![true]);
    state.write().unwrap().remove("page");
    std::thread::sleep(Duration::from_millis(40));
    assert_eq!(client.batch_exists(vec!["page".into()]), vec![false]);
}

/// A probe that never answers is a miss when the batch deadline passes; it does not hold
/// the batch for its own timeout and retries.
#[test]
fn stalled_existence_probes_end_at_the_probe_batch_deadline() {
    let state = Arc::new(RwLock::new(BTreeMap::from([("page".into(), Ok(4))])));
    let mut client = retention_client(state, 0);
    Arc::get_mut(&mut client.inner).unwrap().probe_batch_timeout = Duration::from_millis(60);
    let start = std::time::Instant::now();
    assert_eq!(
        client.batch_exists(vec!["page".into(), "stall".into()]),
        vec![true, false]
    );
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "the probe batch outlived its deadline"
    );
}

#[test]
fn metadata_retention_bounds_writes() {
    let count = RETENTION_TEST_BOUND + 256;
    let mut client = test_client(ReadMode::WriteSuccess);
    let inner = Arc::get_mut(&mut client.inner).unwrap();
    inner.meta_cache_ttl_ms = 3_600_000;
    inner.operation_timeout = Duration::from_secs(10);
    let keys: Vec<String> = (0..count).map(|i| format!("write-{i}")).collect();
    let data = *b"abcd";
    let flags = unsafe {
        client.batch_write_from_ptrs(keys, vec![data.as_ptr() as usize; count], vec![4; count])
    };
    assert!(flags.iter().all(|&ok| ok));
    assert!(client.inner.meta_cache.len() <= RETENTION_TEST_BOUND);
}

fn retention_entry(exists: bool) -> CachedObjEntry {
    CachedObjEntry {
        exists,
        size: if exists { 4 } else { 0 },
        cached_at_ms: now_epoch_ms(),
    }
}

#[test]
fn metadata_retention_updates_at_capacity_do_not_rotate_each_time() {
    let client = retention_client(Arc::new(RwLock::new(BTreeMap::new())), 3_600_000);
    for i in 0..RETENTION_TEST_BOUND {
        client
            .inner
            .cache_metadata(format!("key-{i}"), retention_entry(false));
    }
    for _ in 0..128 {
        client
            .inner
            .cache_metadata("key-0".into(), retention_entry(true));
    }
    assert_eq!(client.inner.meta_cache.len(), RETENTION_TEST_BOUND);
    assert!(client.inner.meta_cache.get("key-0").unwrap().exists);
    assert!(client.inner.meta_cache.contains_key("key-1"));
    client
        .inner
        .cache_metadata("new-key".into(), retention_entry(true));
    assert_eq!(client.inner.meta_cache.len(), 1);
    assert!(client.inner.meta_cache.contains_key("new-key"));
}
