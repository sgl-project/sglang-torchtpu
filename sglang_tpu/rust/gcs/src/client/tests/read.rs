use super::*;

#[test]
fn short_read_is_an_error() {
    let client = test_client(ReadMode::PageChunks(vec![(0, b"ab".to_vec())]));
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(client.read_with_timeout(
        "kv",
        &ReadTarget::Ptr(dst.as_mut_ptr() as usize),
        4,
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
    let result = client.runtime.block_on(client.read_with_timeout(
        "kv",
        &ReadTarget::Ptr(dst.as_mut_ptr() as usize),
        4,
    ));
    assert!(
        result.is_err(),
        "overlapping ranges reported success: {result:?}"
    );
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
    let mut client = test_client(ReadMode::Paced(Pacing::new(Duration::from_millis(150))));
    Arc::get_mut(&mut client.state).unwrap().read_timeout = Duration::from_millis(40);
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
fn stalled_directpath_open_retries_over_tls() {
    // The DirectPath server never answers, as during a stuck ALTS re-handshake.
    let stalled = test_client(ReadMode::Stall);
    let mut client = test_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    let client_state = Arc::get_mut(&mut client.state).unwrap();
    client_state
        .transport
        .set_directpath(Some(&stalled.state.transport));
    client_state.operation_timeout = Duration::from_secs(10);
    client_state.read_timeout = Duration::from_secs(10);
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
        start.elapsed() < Duration::from_secs(7),
        "open deadline did not fire"
    );
}

#[test]
fn a_partial_read_that_retries_rewrites_the_whole_page() {
    for mode in [1, 2, 6] {
        let state = Arc::new(FakeStorage::default());
        state.redirect_mode.store(mode, Ordering::SeqCst);
        let mut client = fake_storage_client(&state);
        if mode == 6 {
            let client_state = Arc::get_mut(&mut client.state).unwrap();
            client_state.transport.set_directpath(None);
        }
        let mut layers = layer_pool(b'.');
        let bases = layer_bases(&mut layers);
        let flags = unsafe {
            client.batch_read_into_pages(vec!["page".into()], vec![1], bases, vec![2, 2], 3)
        };
        assert_eq!(flags, vec![true], "mode {mode}");
        assert_eq!(&layers[0], b"..ab..", "mode {mode}");
        assert_eq!(&layers[1], b"..cd..", "mode {mode}");
        if mode == 1 {
            assert!(
                read_one(&client),
                "an independent read starts without a redirect token"
            );
            assert_eq!(state.reads.load(Ordering::SeqCst), 3);
        }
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
fn a_data_chunk_without_a_crc32c_is_rejected() {
    // Ranges serves data with no checksum; the size check alone cannot catch corruption.
    let client = test_client(ReadMode::Ranges(vec![(0, b"abcd".to_vec())]));
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(client.read_with_timeout(
        "kv",
        &ReadTarget::Ptr(dst.as_mut_ptr() as usize),
        4,
    ));
    assert!(result.unwrap_err().contains("CRC32C"));
}

#[test]
fn a_regional_client_reads_with_read_object_and_a_rapid_client_with_bidi() {
    let (client, calls) = regional(0, false);
    let mut dst = [0u8; 4];
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert_eq!(
        (flags[0], &dst, calls.load(Ordering::SeqCst)),
        (true, b"abcd", 1)
    );
    // The regional fake rejects BidiReadObject to catch a wrong RPC selection.
    let (client, _) = regional(0, true);
    assert!(!read_one(&client));
    let client = test_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    assert!(read_one(&client));
}

#[test]
fn regional_read_waits_out_resource_exhausted() {
    let (mut client, calls) = regional(1, false);
    // Allow time for the first quota backoff (250-500 ms) plus the retry.
    Arc::get_mut(&mut client.state).unwrap().read_timeout = Duration::from_secs(5);
    let started = std::time::Instant::now();
    let mut dst = [0u8; 4];
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert!(flags[0]);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(started.elapsed() >= Duration::from_millis(250));
}

#[test]
fn checksummed_chunks_without_metadata_are_not_a_page() {
    // Every chunk carries a valid CRC32C but no message names the object: not a whole page.
    let chunk = |offset: u64, data: &[u8]| (offset, data.to_vec());
    let client = test_client(ReadMode::PageChunks(vec![chunk(0, b"ab"), chunk(2, b"cd")]));
    assert!(
        read_one(&client),
        "PageChunks with metadata is a valid page"
    );
    let client = test_client(ReadMode::ChecksummedNoMetadata);
    assert!(!read_one(&client));
}

fn plain_client(mode: ReadMode) -> GcsClient {
    test_client_with_options(mode, 1, false)
}

#[test]
fn read_object_joins_chunks_and_rejects_short_and_oversized_objects() {
    let chunk = |data: &[u8]| (0, data.to_vec());
    let client = plain_client(ReadMode::PageChunks(vec![chunk(b"ab"), chunk(b"cd")]));
    let mut dst = [0u8; 4];
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert_eq!((flags[0], &dst), (true, b"abcd"));
    assert!(!read_one(&plain_client(ReadMode::PageChunks(vec![chunk(
        b"ab"
    )]))));
    // The object is 4 bytes but the caller expects 8.
    let mut big = [0u8; 8];
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![big.as_mut_ptr() as usize],
            vec![8],
        )
    };
    assert_eq!(flags, vec![false]);
}

#[test]
fn read_object_rejects_a_crc32c_mismatch_and_a_missing_crc32c() {
    let client = plain_client(ReadMode::Page {
        size: 4,
        corrupt_crc: true,
    });
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(client.read_with_timeout(
        "kv",
        &ReadTarget::Ptr(dst.as_mut_ptr() as usize),
        4,
    ));
    assert!(result.unwrap_err().contains("CRC32C"));
    // Chunks of an object whose metadata and CRC32C are missing are no page.
    assert!(!read_one(&plain_client(ReadMode::Ranges(vec![(
        0,
        b"abcd".to_vec()
    )]))));
}

#[test]
fn read_object_retries_a_failed_open_and_gives_up_on_a_final_status() {
    for (code, fail_times, ok) in [
        (tonic::Code::Unavailable, 1, true),
        (tonic::Code::NotFound, 1, false),
    ] {
        let calls = Arc::new(AtomicUsize::new(0));
        let client = plain_client(ReadMode::FailThenPage {
            code,
            fail_times,
            write: false,
            calls: calls.clone(),
        });
        assert_eq!(read_one(&client), ok, "{code:?}");
        assert_eq!(calls.load(Ordering::SeqCst), if ok { 2 } else { 1 });
    }
}

#[test]
fn stalled_directpath_read_object_open_retries_over_tls() {
    let stalled = test_client(ReadMode::Stall);
    let mut client = plain_client(ReadMode::Page {
        size: 4,
        corrupt_crc: false,
    });
    let client_state = Arc::get_mut(&mut client.state).unwrap();
    client_state
        .transport
        .set_directpath(Some(&stalled.state.transport));
    client_state.read_timeout = Duration::from_secs(10);
    let mut dst = [0u8; 4];
    let start = std::time::Instant::now();
    let flags = unsafe {
        client.batch_read_into_ptrs(
            vec!["page".into()],
            vec![dst.as_mut_ptr() as usize],
            vec![4],
        )
    };
    assert_eq!((flags[0], &dst), (true, b"abcd"));
    assert!(start.elapsed() < Duration::from_secs(7));
}
