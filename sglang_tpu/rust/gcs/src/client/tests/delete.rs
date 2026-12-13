use super::*;

#[test]
fn batch_delete_counts_an_already_deleted_object() {
    // The GC aborts a sweep when fewer objects than asked are reported deleted; one
    // removed between its listing and its delete must not count as a failure.
    let state = Arc::new(FakeStorage::default());
    state
        .objects
        .write()
        .unwrap()
        .insert("here".into(), fake_object_meta("here", 4, 1));
    let client = fake_storage_client(&state);
    let (deleted, error) = client
        .runtime
        .block_on(client.batch_delete_async(vec!["here".into(), "gone".into()]));
    assert_eq!((deleted, error), (2, None));
}

#[test]
fn a_throttled_delete_is_retried() {
    let state = Arc::new(FakeStorage::default());
    state
        .objects
        .write()
        .unwrap()
        .insert("here".into(), fake_object_meta("here", 4, 1));
    state.throttled_deletes.store(2, Ordering::SeqCst);
    let mut client = fake_storage_client(&state);
    // Two jittered pauses can take up to 600 ms, over the fake client's 500 ms deadline.
    Arc::get_mut(&mut client.state).unwrap().operation_timeout = Duration::from_secs(5);
    let (deleted, error) = client
        .runtime
        .block_on(client.batch_delete_async(vec!["here".into()]));
    assert_eq!((deleted, error), (1, None));
    assert!(state.objects.read().unwrap().is_empty());
}

#[test]
fn delete_uses_the_exact_listed_name() {
    let state = Arc::new(FakeStorage::default());
    for key in ["page", "page "] {
        state
            .objects
            .write()
            .unwrap()
            .insert(key.into(), fake_object_meta(key, 4, 1));
    }
    let client = fake_storage_client(&state);
    assert_eq!(client.batch_delete(vec!["page ".into()]), (1, None));
    let objects = state.objects.read().unwrap();
    assert!(objects.contains_key("page"));
    assert!(!objects.contains_key("page "));
}
