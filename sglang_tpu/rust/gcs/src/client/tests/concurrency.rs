use super::super::concurrency::run_concurrently;
use super::*;

#[test]
fn batch_deadline_bounds_reads_queued_behind_the_budget() {
    // 8 stalled pages, 1 in flight, 40 ms per read: 320 ms without the batch deadline.
    let mut client = test_client(ReadMode::Stall);
    let client_state = Arc::get_mut(&mut client.state).unwrap();
    client_state.read_timeout = Duration::from_millis(40);
    client_state.read_batch_timeout = Duration::from_millis(100);
    client_state.read_budget = Semaphore::new(1);
    let mut dst = [0u8; 32];
    let start = std::time::Instant::now();
    let result = unsafe {
        client.batch_read_into_ptrs(
            (0..8).map(|i| format!("page{i}")).collect(),
            (0..8).map(|i| dst.as_mut_ptr() as usize + 4 * i).collect(),
            vec![4; 8],
        )
    };
    assert_eq!(result, vec![false; 8]);
    assert!(
        start.elapsed() < Duration::from_millis(250),
        "batch deadline did not bound the queued reads: {:?}",
        start.elapsed()
    );
}

#[test]
fn concurrent_read_calls_share_one_in_flight_budget() {
    let pacing = Pacing::new(Duration::from_millis(40));
    let mut client = test_client(ReadMode::Paced(pacing.clone()));
    let client_state = Arc::get_mut(&mut client.state).unwrap();
    client_state.read_budget = Semaphore::new(2);
    let callers: Vec<_> = (0..2)
        .map(|_| {
            let client = client.clone();
            std::thread::spawn(move || {
                let mut bufs = [[0u8; 4]; 4];
                (read_pages(&client, &mut bufs), bufs)
            })
        })
        .collect();
    for caller in callers {
        let (flags, bufs) = caller.join().unwrap();
        assert_eq!(flags, vec![true; 4]);
        assert!(bufs.iter().all(|b| b == b"abcd"));
    }
    // Two calls of four reads: a per-call budget would let all eight overlap.
    assert_eq!(pacing.peak_open.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn submission_stays_bounded_and_failures_keep_their_input_slot() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let completed = Arc::new(AtomicUsize::new(0));
    let jobs = (0..5).map(|index| {
        // Check when the job is created, before its future is polled.
        assert!(index < completed.load(Ordering::Relaxed) + 2);
        let completed = completed.clone();
        async move {
            if index == 0 {
                tokio::task::yield_now().await;
            }
            completed.fetch_add(1, Ordering::Relaxed);
            if index == 1 {
                Err("failed".to_string())
            } else {
                Ok(index)
            }
        }
    });
    let result = run_concurrently(2, jobs).await;
    assert_eq!(result.values, [Some(0), None, Some(2), Some(3), Some(4)]);
    assert_eq!(result.failures, 1);
    assert_eq!(result.first_error.as_deref(), Some("failed"));
}

#[tokio::test]
async fn a_panicked_job_is_counted_and_other_jobs_finish() {
    let jobs = (0..3).map(|i| async move {
        assert_ne!(i, 1, "injected failure");
        Ok(i)
    });
    let result = run_concurrently(2, jobs).await;
    assert_eq!(result.values, [Some(0), None, Some(2)]);
    assert_eq!(result.failures, 1);
    assert!(result.first_error.is_some());
}
