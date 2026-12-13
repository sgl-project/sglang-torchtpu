use super::*;

#[test]
fn stalled_read_and_write_are_bounded() {
    let mut client = test_client(ReadMode::Stall);
    let client_state = Arc::get_mut(&mut client.state).unwrap();
    client_state.operation_timeout = Duration::from_millis(40);
    client_state.read_timeout = Duration::from_millis(40);
    let mut dst = [0u8; 4];
    let result = client.runtime.block_on(async {
        tokio::time::timeout(
            Duration::from_millis(500),
            client.read_with_timeout("page", &ReadTarget::Ptr(dst.as_mut_ptr() as usize), 4),
        )
        .await
    });
    assert!(result.expect("read was not bounded").is_err());
    let result = client.runtime.block_on(async {
        tokio::time::timeout(
            Duration::from_millis(500),
            client.write_from_ptr_with_timeout("page", dst.as_ptr() as usize, 4),
        )
        .await
    });
    assert!(result.expect("write was not bounded").is_err());
}

#[test]
fn a_transient_status_is_retried_over_tls_and_a_final_one_is_not() {
    // The TLS path used to give up on the first Unavailable, while DirectPath retried even
    // NotFound four times.
    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::Unavailable,
        fail_times: 1,
        write: false,
        calls: calls.clone(),
    });
    assert!(read_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::NotFound,
        fail_times: usize::MAX,
        write: false,
        calls: calls.clone(),
    });
    assert!(!read_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn a_transport_error_is_retried() {
    // tonic reports a reset connection as Code::Unknown ("transport error").
    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::Unknown,
        fail_times: 1,
        write: false,
        calls: calls.clone(),
    });
    assert!(read_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    let calls = Arc::new(AtomicUsize::new(0));
    let client = test_client(ReadMode::FailThenPage {
        code: tonic::Code::Unknown,
        fail_times: 1,
        write: true,
        calls: calls.clone(),
    });
    assert!(write_one(&client));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}
