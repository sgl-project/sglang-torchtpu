//! Read paths: whole pages, deadlines, redirects and retries.

use super::*;

#[test]
fn short_read_is_an_error() {
    let client = test_client(ReadMode::PageChunks(vec![(0, b"ab".to_vec())]));
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(client.read_bounded(
        "kv",
        &Dst::Ptr(dst.as_mut_ptr() as usize),
        4,
        None,
    ));
    assert!(result.is_err(), "short read reported success: {result:?}");
}

#[test]
fn duplicate_ranges_cannot_hide_missing_bytes() {
    let client = test_client(ReadMode::PageChunks(vec![
        (0, b"ab".to_vec()),
        (0, b"cd".to_vec()),
    ]));
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(client.read_bounded(
        "kv",
        &Dst::Ptr(dst.as_mut_ptr() as usize),
        4,
        None,
    ));
    assert!(
        result.is_err(),
        "overlapping ranges reported success: {result:?}"
    );
}

#[test]
fn invalid_pointer_ranges_are_rejected_before_reading() {
    let client = test_client(ReadMode::Ranges(Vec::new()));
    for (ptr, size) in [(0, 1), (usize::MAX, 2)] {
        let result = client
            .runtime
            .block_on(client.read_bounded("kv", &Dst::Ptr(ptr), size, None));
        assert!(
            result.is_err(),
            "invalid pointer range accepted: {result:?}"
        );
    }
}

// Two layers of 2 bytes, three pages: page p of layer l sits at layers[l][2p..2p+2].
fn layer_pool(fill: u8) -> [[u8; 6]; 2] {
    [[fill; 6]; 2]
}

fn layer_bases(layers: &mut [[u8; 6]; 2]) -> Vec<usize> {
    layers.iter_mut().map(|l| l.as_mut_ptr() as usize).collect()
}

#[test]
fn a_chunk_that_spans_layers_is_split_at_the_layer_boundary() {
    let client = test_client(ReadMode::PageChunks(vec![
        (0, b"a".to_vec()),
        (1, b"bcd".to_vec()),
    ]));
    let mut layers = layer_pool(b'.');
    let layout = Arc::new(PageLayout::new(layer_bases(&mut layers), vec![2, 2], 3).unwrap());
    let result = client
        .runtime
        .block_on(client.read_bounded("kv", &Dst::Page(layout, 2), 4, None));
    assert_eq!(result, Ok(4));
    assert_eq!(&layers[0], b"....ab");
    assert_eq!(&layers[1], b"....cd");
}

#[test]
fn page_reads_with_a_bad_layout_start_no_io_and_touch_nothing() {
    let client = test_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    let keys = || vec!["a".to_string(), "b".to_string()];
    let mut layers = layer_pool(b'.');
    let bases = layer_bases(&mut layers);
    let bad = [
        // duplicate page, page outside the pool, null base, overlapping layers,
        // one page id per key missing
        (vec![0, 0], bases.clone(), 3),
        (vec![0, 3], bases.clone(), 3),
        (vec![0, 1], vec![0, bases[1]], 3),
        (vec![0, 1], vec![bases[0], bases[0] + 2], 3),
        (vec![0], bases.clone(), 3),
    ];
    for (pages, bases, blocks) in bad {
        let flags =
            unsafe { client.batch_read_into_pages(keys(), pages, bases, vec![2, 2], blocks) };
        assert_eq!(flags, vec![false, false]);
    }
    assert_eq!(layers, layer_pool(b'.'));
}

#[test]
fn a_page_with_the_wrong_object_size_is_not_valid() {
    let client = test_client(ReadMode::Page {
        size: 5,
        corrupt_crc: false,
    });
    let mut layers = layer_pool(b'.');
    let bases = layer_bases(&mut layers);
    let flags =
        unsafe { client.batch_read_into_pages(vec!["page".into()], vec![0], bases, vec![2, 2], 3) };
    assert_eq!(flags, vec![false]);
}

#[test]
fn whole_page_batch_requires_metadata_and_verifies_supplied_crc() {
    for (mode, expected) in [
        (ReadMode::Ranges(vec![(0, b"abcd".to_vec())]), false),
        (
            ReadMode::Page {
                size: 4,
                corrupt_crc: true,
            },
            false,
        ),
        (
            ReadMode::Page {
                size: 4,
                corrupt_crc: false,
            },
            true,
        ),
    ] {
        let client = test_client(mode);
        let mut dst = [0u8; 4];
        assert_eq!(
            unsafe {
                client.batch_read_into_ptrs(
                    vec!["page".into()],
                    vec![dst.as_mut_ptr() as usize],
                    vec![4],
                )
            },
            vec![expected]
        );
    }
}

#[test]
fn pointer_deadline_returns_a_miss_and_no_late_write() {
    let mut client = test_client(ReadMode::Delayed);
    Arc::get_mut(&mut client.inner).unwrap().operation_timeout = Duration::from_millis(40);
    let mut dst = [0u8; 4];
    let start = std::time::Instant::now();
    let result = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert!(
        start.elapsed() < Duration::from_millis(140),
        "deadline did not bound the read"
    );
    assert_eq!(result, vec![false]);
    dst.fill(99);
    std::thread::sleep(Duration::from_millis(220));
    assert_eq!(
        dst, [99; 4],
        "raw destination changed after timeout returned"
    );
}

#[test]
fn stalled_read_and_write_are_bounded() {
    let mut client = test_client(ReadMode::Stall);
    Arc::get_mut(&mut client.inner).unwrap().operation_timeout = Duration::from_millis(40);
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(async {
        tokio::time::timeout(
            Duration::from_millis(500),
            client.read_bounded("page", &Dst::Ptr(dst.as_mut_ptr() as usize), 4, None),
        )
        .await
    });
    assert!(result.expect("read was not bounded").is_err());
    let result = client.runtime.block_on(async {
        tokio::time::timeout(
            Duration::from_millis(500),
            client.write_from_ptr_bounded("page", dst.as_ptr() as usize, 4),
        )
        .await
    });
    assert!(result.expect("write was not bounded").is_err());
}

/// With only a per-operation timeout, six stalled operations on two slots would take
/// three timeouts in a row. The batch deadline also covers the wait for a slot.
#[test]
fn a_stalled_batch_ends_at_its_own_deadline_not_once_per_queued_operation() {
    let mut client = test_client(ReadMode::Stall);
    let inner = Arc::get_mut(&mut client.inner).unwrap();
    inner.operation_timeout = Duration::from_secs(10);
    inner.page_batch_timeout = Duration::from_millis(60);
    inner.read_budget = Arc::new(Semaphore::new(2));
    let mut bufs = [[7u8; 4]; 6];
    let keys: Vec<String> = (0..6).map(|i| format!("k{i}")).collect();
    let ptrs = bufs.iter_mut().map(|b| b.as_mut_ptr() as usize).collect();

    let start = std::time::Instant::now();
    let flags = unsafe { client.batch_read_into_ptrs(keys.clone(), ptrs, vec![4; 6]) };
    assert_eq!(flags, vec![false; 6]);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "the read batch outlived its deadline"
    );

    let start = std::time::Instant::now();
    let src = vec![bufs[0].as_ptr() as usize; 6];
    let flags = unsafe { client.batch_write_from_ptrs(keys, src, vec![4; 6]) };
    assert_eq!(flags, vec![false; 6]);
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "the write batch outlived its deadline"
    );
}

#[test]
fn stalled_directpath_open_retries_over_tls() {
    // The DirectPath server never answers, as during a stuck ALTS re-handshake.
    let stalled = test_client(ReadMode::Stall);
    let mut client = test_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    let inner = Arc::get_mut(&mut client.inner).unwrap();
    inner.bidi_channels = stalled.inner.bidi_channels.clone();
    inner.using_directpath = true;
    inner.operation_timeout = Duration::from_secs(10);
    let mut dst = [0u8; 4];
    let start = std::time::Instant::now();
    let result = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert_eq!(result, vec![true]);
    assert_eq!(&dst, b"abcd");
    assert!(
        start.elapsed() < Duration::from_secs(3),
        "open deadline did not fire"
    );
}

#[test]
fn fresh_lookup_retries_a_transient_error_instead_of_reporting_a_miss() {
    let state = Arc::new(RwLock::new(BTreeMap::from([("flaky".into(), Ok(4))])));
    let client = test_client(ReadMode::Metadata(state));
    assert_eq!(client.batch_exists_fresh(vec!["flaky".into()]), vec![true]);
}

#[test]
fn a_partial_read_that_retries_rewrites_the_whole_page() {
    for mode in [1, 2, 6] {
        let state = Arc::new(FakeStorage::default());
        state.redirect_mode.store(mode, Ordering::SeqCst);
        let mut client = fake_storage_client(&state);
        if mode == 6 {
            Arc::get_mut(&mut client.inner).unwrap().using_directpath = true;
        }
        let mut layers = layer_pool(b'.');
        let bases = layer_bases(&mut layers);
        let flags = unsafe {
            client.batch_read_into_pages(vec!["page".into()], vec![1], bases, vec![2, 2], 3)
        };
        assert_eq!(flags, vec![true], "mode {mode}");
        assert_eq!(&layers[0], b"..ab..", "mode {mode}");
        assert_eq!(&layers[1], b"..cd..", "mode {mode}");
    }
}

#[test]
fn whole_page_retry_rejects_incompatible_metadata() {
    for mode in [3, 4, 5] {
        let state = Arc::new(FakeStorage::default());
        state.redirect_mode.store(mode, Ordering::SeqCst);
        let client = fake_storage_client(&state);
        let mut dst = [99; 4];
        assert_eq!(
            unsafe {
                client.batch_read_into_ptrs(
                    vec!["page".into()],
                    vec![dst.as_mut_ptr() as usize],
                    vec![4],
                )
            },
            vec![false],
            "mode {mode}"
        );
    }
}

#[test]
fn a_written_page_carries_its_bytes_and_crc32c() {
    let chunks = Arc::new(Mutex::new(Vec::new()));
    let client = test_client(ReadMode::WriteCapture(chunks.clone()));
    // Three write messages: two full chunks and a tail.
    let page: Vec<u8> = (0..2 * MAX_WRITE_CHUNK_BYTES + 777)
        .map(|i| (i % 251) as u8)
        .collect();
    let flags = unsafe {
        client.batch_write_from_ptrs(
            vec!["page".into()],
            vec![page.as_ptr() as usize],
            vec![page.len()],
        )
    };
    assert_eq!(flags, vec![true]);
    let chunks = chunks.lock().unwrap();
    assert_eq!(chunks.len(), 3);
    assert_eq!(
        chunks.iter().flat_map(|c| c.0.clone()).collect::<Vec<_>>(),
        page
    );
    for (data, crc, _) in chunks.iter() {
        assert_eq!(*crc, crc32c::crc32c(data));
    }
    assert_eq!(chunks[2].2, Some(crc32c::crc32c(&page)));
}
