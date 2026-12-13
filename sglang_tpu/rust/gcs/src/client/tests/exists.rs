use super::*;

#[test]
fn fresh_exists_check_retries_a_transient_error_instead_of_reporting_a_miss() {
    let state = Arc::new(RwLock::new(BTreeMap::from([("flaky".into(), Ok(4))])));
    let client = test_client(ReadMode::Metadata(state));
    assert_eq!(client.batch_exists(vec!["flaky".into()]), vec![Some(true)]);
}

#[test]
fn an_exists_check_retries_only_statuses_that_may_succeed() {
    let state = Arc::new(RwLock::new(BTreeMap::from([(
        "denied".into(),
        Err(tonic::Code::PermissionDenied),
    )])));
    let client = test_client(ReadMode::Metadata(state));
    assert_eq!(client.batch_exists(vec!["denied".into()]), vec![None]);
    assert_eq!(DENIED_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(client.stats()["exists_failures"], 1);
}

#[test]
fn regional_exists_check_waits_out_throttling_instead_of_reporting_a_miss() {
    let (mut client, calls) = regional(1, false);
    Arc::get_mut(&mut client.state).unwrap().read_timeout = Duration::from_secs(5);
    let started = std::time::Instant::now();
    assert_eq!(client.batch_exists(vec!["page".into()]), vec![Some(true)]);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert!(started.elapsed() >= Duration::from_millis(250));
    assert_eq!(client.stats()["quota_retries"], 1);
}

#[test]
fn rapid_reports_only_finalized_objects_as_hits() {
    let state = Arc::new(FakeStorage::default());
    let mut page = fake_object_meta("page", 4, 7);
    page.has_finalize_time = false;
    state.objects.write().unwrap().insert("page".into(), page);
    let client = fake_storage_client(&state);
    assert_eq!(client.batch_exists(vec!["page".into()]), vec![Some(false)]);
    state
        .objects
        .write()
        .unwrap()
        .get_mut("page")
        .unwrap()
        .has_finalize_time = true;
    assert_eq!(client.batch_exists(vec!["page".into()]), vec![Some(true)]);
}
