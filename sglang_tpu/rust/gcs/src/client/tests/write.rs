use super::*;

#[test]
fn a_written_page_carries_its_bytes_and_crc32c() {
    // Three write messages (two full chunks and a tail), and one exactly full chunk whose
    // object CRC is the chunk CRC.
    for (size, messages) in [
        (2 * MAX_WRITE_CHUNK_BYTES + 777, 3),
        (MAX_WRITE_CHUNK_BYTES, 1),
    ] {
        let chunks = Arc::new(Mutex::new(Vec::new()));
        let client = test_client(ReadMode::WriteCapture(chunks.clone()));
        let page: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let flags = unsafe {
            client.batch_write_from_ptrs(
                vec!["page".into()],
                vec![page.as_ptr() as usize],
                vec![page.len()],
            )
        };
        assert_eq!(flags, vec![true]);
        let chunks = chunks.lock().unwrap();
        assert_eq!(chunks.len(), messages);
        assert!(chunks.iter().flat_map(|c| &c.0).eq(page.iter()));
        for (data, crc, _) in chunks.iter() {
            assert_eq!(*crc, crc32c::crc32c(data));
        }
        assert_eq!(chunks[messages - 1].2, Some(crc32c::crc32c(&page)));
    }
}

#[test]
fn a_rejected_write_fails_once_and_is_counted() {
    // InvalidArgument (a bad key) is final: no retry, and the next write is unaffected.
    let client = test_client(ReadMode::WriteInvalid);
    assert!(!write_one(&client));
    assert_eq!(client.stats()["write_failures"], 1);
}

#[test]
fn rapid_requires_a_final_resource_for_pages_and_claims() {
    for mode in [
        ReadMode::WriteOpenOnly,
        ReadMode::WriteProgressOnly,
        ReadMode::WriteNoResponse,
    ] {
        let client = test_client(mode);
        assert!(!write_one(&client));
        assert_eq!(client.stats()["write_failures"], 1);
        assert!(client.create_if_absent("claim").is_err());
    }
    assert!(test_client(ReadMode::WriteSuccess)
        .create_if_absent("claim")
        .unwrap());
}

#[test]
fn regional_writes_accept_a_resource_without_finalize_time() {
    let client = test_client_with_options(ReadMode::WriteOpenOnly, 1, false);
    assert!(write_one(&client));
    assert!(client.create_if_absent("claim").unwrap());
}

#[test]
fn a_write_of_no_bytes_is_refused() {
    let client = test_client(ReadMode::WriteSuccess);
    let flags = unsafe { client.batch_write_from_ptrs(vec!["page".into()], vec![0], vec![0]) };
    assert_eq!(flags, vec![false]);
}

#[test]
fn a_transient_write_status_is_retried_and_a_final_one_is_not() {
    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::Unavailable,
        fail_times: 1,
        write: true,
        calls: calls.clone(),
    });
    assert!(write_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::PermissionDenied,
        fail_times: usize::MAX,
        write: false,
        calls: calls.clone(),
    });
    assert!(!write_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn create_only_write_accepts_an_existing_page() {
    // Create-only page writes: FailedPrecondition with an object of the page size there means
    // the content-named page is stored.
    let (client, _) = regional(0, false);
    assert!(write_one(&client));
    let (client, _) = regional(0, true);
    assert!(!write_one(&client));
}

#[test]
fn a_refused_create_only_write_with_no_matching_object_fails() {
    // The bucket refused the write itself (a Rapid bucket sent a plain write, say): nothing
    // of the page size is stored, so the page must not count as written.
    let (client, _) = regional(0, false);
    let data = *b"abcdef";
    let write = |key: &str, size: usize| unsafe {
        client.batch_write_from_ptrs(vec![key.into()], vec![data.as_ptr() as usize], vec![size])
    };
    assert_eq!(write("missing", 4), vec![false]);
    // The stored object has 4 bytes, not 6.
    assert_eq!(write("page", 6), vec![false]);
}

#[test]
fn create_only_write_spec_sets_generation_match_zero() {
    let spec = |create_only| FirstWriteSpec {
        bucket: "b",
        object: "o",
        create_only,
    };
    let write_spec = |create_only| {
        let msg = encode_bidi_write_request(Some(spec(create_only)), 0, &[], true, Some(0), true);
        proto_bytes(&msg, 2)
    };
    assert_eq!(optional_proto_int(&write_spec(true), 3), Some(0));
    assert_eq!(optional_proto_int(&write_spec(false), 3), None);
}

#[test]
fn an_in_flight_write_counts_as_active_on_its_channel() {
    let client = test_client_with_channels(ReadMode::Stall, 2);
    let buf = [0u8; 4];
    client.runtime.block_on(async {
        let writer = client.clone();
        let src = buf.as_ptr() as usize;
        let write =
            tokio::spawn(async move { writer.write_from_ptr_with_timeout("page", src, 4).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(client.state.transport.active_streams(), 1);
        assert!(write.await.unwrap().is_err());
        assert_eq!(client.state.transport.active_streams(), 0);
    });
}
