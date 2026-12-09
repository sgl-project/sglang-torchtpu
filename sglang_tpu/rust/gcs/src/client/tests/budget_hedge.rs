//! Read budget, tail hedging, channel picking and read configuration.

use super::*;

fn read_pages(client: &GcsClient, bufs: &mut [[u8; 4]]) -> Vec<bool> {
    let keys = (0..bufs.len()).map(|i| format!("k{i}")).collect();
    let ptrs = bufs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();
    unsafe { client.batch_read_into_ptrs(keys, ptrs, vec![4; bufs.len()]) }
}

#[test]
fn concurrent_read_calls_share_one_in_flight_budget() {
    let pacing = Pacing::new(None, Duration::from_millis(40));
    let mut client = test_client(ReadMode::Paced(pacing.clone()));
    let inner = Arc::get_mut(&mut client.inner).unwrap();
    inner.read_budget = Arc::new(Semaphore::new(2));
    inner.tail_hedge = false;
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

#[test]
fn a_straggling_read_is_rescued_by_its_hedge() {
    let pacing = Pacing::new(Some(0), Duration::from_millis(5));
    let client = test_client(ReadMode::Paced(pacing.clone()));
    let mut bufs = [[0u8; 4]; 10];
    assert_eq!(read_pages(&client, &mut bufs), vec![true; 10]);
    assert!(bufs.iter().all(|b| b == b"abcd"));
    let telemetry = &client.inner.telemetry;
    assert_eq!(telemetry.hedges_fired.load(Ordering::Relaxed), 1);
    assert_eq!(telemetry.hedges_won.load(Ordering::Relaxed), 1);
    assert_eq!(pacing.requests.load(Ordering::SeqCst), 11);
}

#[test]
fn a_hedge_needs_a_free_slot_of_the_read_budget() {
    // The last of ten serial reads straggles; with one slot its hedge has none.
    for (budget, hedge_fires) in [(1, 0), (2, 1)] {
        let pacing = Pacing::new(Some(9), Duration::from_millis(5));
        let mut client = test_client(ReadMode::Paced(pacing.clone()));
        Arc::get_mut(&mut client.inner).unwrap().read_budget = Arc::new(Semaphore::new(budget));
        let mut bufs = [[0u8; 4]; 10];
        let flags = read_pages(&client, &mut bufs);
        let telemetry = &client.inner.telemetry;
        assert_eq!(telemetry.hedges_fired.load(Ordering::Relaxed), hedge_fires);
        assert_eq!(
            flags.iter().filter(|ok| !**ok).count(),
            1 - hedge_fires as usize
        );
        assert!(pacing.peak_open.load(Ordering::SeqCst) <= budget);
    }
}

#[test]
fn a_hedge_waits_for_a_busy_budget_to_free_up_and_is_not_lost() {
    // Budget 3: one slot is held elsewhere, the straggler and the nine others use the rest,
    // so no slot is free when the hedge timer is due. It must fire once the slot frees.
    let pacing = Pacing::new(Some(9), Duration::from_millis(5));
    let mut client = test_client(ReadMode::Paced(pacing));
    Arc::get_mut(&mut client.inner).unwrap().read_budget = Arc::new(Semaphore::new(3));
    let held = client
        .inner
        .read_budget
        .clone()
        .try_acquire_owned()
        .unwrap();
    let releaser = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        drop(held);
    });
    let mut bufs = [[0u8; 4]; 10];
    let flags = read_pages(&client, &mut bufs);
    releaser.join().unwrap();
    assert_eq!(flags, vec![true; 10]);
    assert_eq!(
        client.inner.telemetry.hedges_fired.load(Ordering::Relaxed),
        1
    );
}

#[test]
fn streams_start_on_the_least_active_channel_whether_they_read_or_write() {
    let client = test_client_with_channels(ReadMode::Ranges(Vec::new()), 3);
    // `pick_channel` serves both `read_impl` and `write_from_ptr_impl`: held streams of
    // either kind spread over the channels, and a released one frees its channel.
    let (_, _, first) = client.pick_channel(false);
    let (_, _, second) = client.pick_channel(false);
    let (_, _, third) = client.pick_channel(false);
    let mut used = vec![first.index(), second.index(), third.index()];
    used.sort_unstable();
    assert_eq!(used, vec![0, 1, 2]);
    let freed = second.index();
    drop(second);
    let (_, _, next) = client.pick_channel(false);
    assert_eq!(next.index(), freed);
}

#[test]
fn an_in_flight_write_counts_as_active_on_its_channel() {
    let client = test_client_with_channels(ReadMode::Stall, 2);
    let buf = [0u8; 4];
    let active = |client: &GcsClient| {
        client
            .inner
            .ctrl_load
            .iter()
            .map(|load| load.load(Ordering::Relaxed))
            .sum::<usize>()
    };
    client.runtime.block_on(async {
        let writer = client.clone();
        let src = buf.as_ptr() as usize;
        let write =
            tokio::spawn(async move { writer.write_from_ptr_bounded("page", src, 4).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(active(&client), 1);
        assert!(write.await.unwrap().is_err());
        assert_eq!(active(&client), 0);
    });
}
